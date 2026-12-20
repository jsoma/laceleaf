"""Cross-project joins, SQL guardrails, lock timeouts, status after reference edits, and repeated search-helper registration."""
from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import duckdb
import pyarrow as pa
import pytest

import laceleaf
from laceleaf.core.scan import install_sql_helpers
from laceleaf.errors import LaceleafError
from laceleaf.storage.sqlite import SQLiteCatalog


def test_cross_project_getitem_relations_share_connection_for_joins(tmp_path: Path) -> None:
    """Bucket.__getitem__ uses one shared cursor so cross-project Relations join directly."""
    with laceleaf.open(tmp_path / "cross_proj", create=True) as b:
        b.project("alice").project("project_a")
        b.project("alice").project("project_b")
        b.add_table(
            "alice.project_a.names",
            [{"id": 1, "name": "alpha"}, {"id": 2, "name": "shared_a"}],
            key="id",
        )
        b.add_table(
            "alice.project_b.names",
            [{"id": 2, "name": "shared_b"}, {"id": 3, "name": "gamma"}],
            key="id",
        )
        proj_a = b.project("alice").project("project_a")
        proj_b = b.project("alice").project("project_b")
        a_rel = proj_a["names"].set_alias("a")
        b_rel = proj_b["names"].set_alias("b")

        both = a_rel.join(b_rel, "a.id = b.id").project("a.name, b.name").order("1").fetchall()
        assert both == [("shared_a", "shared_b")]

        only_a = a_rel.join(b_rel, "a.id = b.id", how="anti").project("a.name").fetchall()
        assert only_a == [("alpha",)]


def test_sql_select_validation_and_tables_guardrails(tmp_path: Path) -> None:
    """_run_select enforces read-only single SELECT and validates tables= aliases and bucket ownership."""
    with laceleaf.open(tmp_path / "main_bucket", create=True) as b:
        b.add_table("items", [{"id": 1, "val": "v1"}], key="id")

        @laceleaf.tool(columns={"tag": str})
        def tagger(row: laceleaf.Row) -> dict[str, Any]:
            return {"tag": row["val"]}

        b.run(tagger, over="items", into="tagged")
        p_root = b.project("alice")
        p_child = p_root.project("housing")
        b.add_table("alice.parent_tbl", [{"id": 1, "x": "p"}], key="id")
        b.add_table("alice.housing.local_tbl", [{"id": 1, "x": "c"}], key="id")

        # Read-only / single-SELECT checks.
        for bad, code in (
            ("CREATE TABLE nope AS SELECT 1", "read_only"),
            ("SELECT 1; SELECT 2", "read_only"),
            ("SELECT * FROM missing_tbl", "invalid_sql"),
            ("SELECT FROM", "invalid_sql"),
        ):
            with pytest.raises(LaceleafError) as exc:
                b.sql(bad)
            assert exc.value.code == code

        # Duplicate aliases (case-insensitive).
        with pytest.raises(LaceleafError) as exc_dup:
            b.sql("SELECT * FROM picks", tables={"picks": b["items"], "PICKS": b["items"]})
        assert exc_dup.value.code == "name_collision"

        # Visible name collisions in root and project search chain (including _status and citations).
        for alias in ("items", "ITEMS", "tagged", "TAGGED_STATUS", "citations"):
            with pytest.raises(LaceleafError) as exc_col:
                b.sql("SELECT 1", tables={alias: b["items"]})
            assert exc_col.value.code == "name_collision"

        for alias in ("local_tbl", "PARENT_TBL", "items", "tagged_status"):
            with pytest.raises(LaceleafError) as exc_pcol:
                p_child.sql("SELECT 1", tables={alias: b["items"]})
            assert exc_pcol.value.code == "name_collision"

        # Non-Relation value and raw DuckDB relation rejected.
        with pytest.raises(LaceleafError) as exc_str:
            b.sql("SELECT * FROM x", tables={"x": "items"})  # type: ignore[dict-item]
        assert exc_str.value.code == "invalid_argument"

        with pytest.raises(LaceleafError) as exc_raw:
            b.sql("SELECT * FROM x", tables={"x": duckdb.sql("SELECT 1 AS a")})  # type: ignore[dict-item]
        assert exc_raw.value.code == "invalid_argument"

        # Different bucket Relation rejected.
        with laceleaf.open(tmp_path / "other_bucket", create=True) as other:
            other.add_table("t", [{"id": 1}], key="id")
            with pytest.raises(LaceleafError) as exc_other:
                b.sql("SELECT * FROM theirs", tables={"theirs": other["t"]})
            assert exc_other.value.code == "invalid_argument"

        # Same-bucket snapshot Relation is still allowed.
        b.snapshot("snap1")
        b.add_table("items", [{"id": 1, "val": "v2"}], key="id", mode="replace")
        with laceleaf.open(tmp_path / "main_bucket", snapshot="snap1") as snap:
            rows = b.sql(
                "SELECT cur.val AS cur_val, old.val AS old_val FROM items cur JOIN prev old ON cur.id = old.id",
                tables={"prev": snap["items"]},
            ).rows()
            assert rows == [{"cur_val": "v2", "old_val": "v1"}]


def test_bucket_not_found_and_lock_timeout_validation_and_waiting(tmp_path: Path) -> None:
    """Bucket.__init__ raises bucket_not_found, validates lock_timeout, and wires it to SQLiteCatalog.worker_lock."""
    with pytest.raises(LaceleafError) as exc_missing:
        laceleaf.open(tmp_path / "missing_bucket")
    assert exc_missing.value.code == "bucket_not_found"

    with pytest.raises(LaceleafError) as exc_snap_missing:
        laceleaf.open(tmp_path / "missing_bucket", snapshot="s1")
    assert exc_snap_missing.value.code == "bucket_not_found"

    for bad_timeout in (-0.1, True, float("inf"), float("nan"), "5"):
        with pytest.raises(LaceleafError) as exc_bad:
            laceleaf.open(tmp_path / "bad_timeout", create=True, lock_timeout=bad_timeout)  # type: ignore[arg-type]
        assert exc_bad.value.code == "invalid_argument"

    root = tmp_path / "lock_bucket"
    with laceleaf.open(root, create=True) as b_init:
        b_init.add_table("t", [{"id": 1}], key="id")

    # Zero timeout fails immediately when worker_lock is held; positive timeout waits and succeeds.
    cat_holder = SQLiteCatalog(root, lock_timeout=0.0)
    with laceleaf.open(root, lock_timeout=0.0) as b_zero, laceleaf.open(root, lock_timeout=2.0) as b_wait:
        acquired = threading.Event()
        release = threading.Event()
        waiter_ok = threading.Event()
        waiter_err: list[BaseException] = []

        def hold() -> None:
            with cat_holder.worker_lock():
                acquired.set()
                release.wait(5.0)

        def wait_acquire() -> None:
            try:
                with b_wait.catalog.worker_lock():
                    waiter_ok.set()
            except BaseException as exc:  # pragma: no cover - asserted below
                waiter_err.append(exc)

        t_hold = threading.Thread(target=hold)
        t_hold.start()
        assert acquired.wait(2.0)
        try:
            with pytest.raises(LaceleafError) as exc_busy:
                with b_zero.catalog.worker_lock():
                    pass
            assert exc_busy.value.code == "bucket_busy"

            t_wait = threading.Thread(target=wait_acquire)
            t_wait.start()
            time.sleep(0.08)
            release.set()
            t_wait.join(5.0)
            assert not waiter_err
            assert waiter_ok.is_set()
        finally:
            release.set()
            t_hold.join(5.0)


def test_status_view_tracks_stale_whole_ref_inputs_and_clears_after_rerun(tmp_path: Path) -> None:
    """Status view marks live rows out_of_date when a referenced view SQL or upstream layer changes."""
    with laceleaf.open(tmp_path / "status_bucket", create=True) as b:
        b.add_table("items", [{"id": 1, "body": "v1"}], key="id")
        b.add_table("src", [{"id": 10}], key="id")
        b.save_view("ref_v", "SELECT id, body FROM items WHERE id = 1")

        @laceleaf.tool(columns={"out": str})
        def use_ref(row: laceleaf.Row) -> dict[str, Any]:
            rows = row.reference["ref_v"].fetchall()
            return {"out": str(rows[0][1])}

        b.run(use_ref, over="src", reference=["ref_v"], into="derived_out")
        assert b.sql("SELECT state FROM derived_out_status").fetchone() == ("done",)

        # Updating referenced view SQL marks status view out_of_date.
        b.save_view("ref_v", "SELECT id, upper(body) AS body FROM items WHERE id = 1")
        assert b.sql("SELECT state FROM derived_out_status").fetchone() == ("out_of_date",)

        # Rerunning clears out_of_date.
        b.run(use_ref, over="src", reference=["ref_v"], into="derived_out")
        assert b.sql("SELECT state FROM derived_out_status").fetchone() == ("done",)
        assert b.sql("SELECT out FROM derived_out").fetchone() == ("V1",)

        # Updating upstream table under ref_v marks status view out_of_date again.
        b.add_table("items", [{"id": 1, "body": "v2"}], key="id", mode="replace")
        assert b.sql("SELECT state FROM derived_out_status").fetchone() == ("out_of_date",)


def test_lazy_fts_replacement_scan_and_repeated_udf_registration(tmp_path: Path) -> None:
    """Lazy search replacement scans use a fresh cursor, and repeated laceleaf_text / laceleaf_text_chars calls succeed."""
    txt = tmp_path / "sample.txt"
    txt.write_text("Bridge inspection report for Main Street Bridge.", encoding="utf-8")

    with laceleaf.open(tmp_path / "fts_udf_bucket", create=True) as b:
        b.add_files("files", [txt])
        b.add_table("docs", pa.table({"id": [1, 2], "text": ["bridge report", "other note"]}), key="id")

        # Repeated b.chunks("files") on the same revision handle does not raise NotImplementedException.
        c1 = b.chunks("files", chars=20, overlap=5).fetchall()
        c2 = b.chunks("files", chars=20, overlap=5).fetchall()
        assert len(c1) >= 2 and c1 == c2

        # Repeated install_sql_helpers on the same DuckDB connection does not raise NotImplementedException.
        con = duckdb.connect(":memory:")
        try:
            install_sql_helpers(con, blobs_dir=b.path / "blobs")
            install_sql_helpers(con, blobs_dir=b.path / "blobs")
        finally:
            con.close()

        # Lazy FTS replacement scan on b._queries works without ResourceInUseException.
        h = b["docs"].search("bridge", column="text").limit(2)
        ids = [r[0] for r in b._queries.sql("SELECT id FROM h ORDER BY score DESC").fetchall()]
        assert ids == [1]


def test_non_bool_reuse_and_strict_rejected(tmp_path: Path) -> None:
    """_resolve_tool passes raw reuse/strict without bool() coercion so non-bools raise invalid_argument."""
    @laceleaf.tool(columns={"v": int})
    def echo_id(row: laceleaf.Row) -> dict[str, Any]:
        return {"v": row["id"]}

    with laceleaf.open(tmp_path / "reuse_bool_bucket", create=True) as b:
        b.add_table("docs", [{"id": 1}], key="id")
        for call in (
            lambda: b["docs"].plan(echo_id, into="out", reuse="no"),  # type: ignore[arg-type]
            lambda: b["docs"].run(echo_id, into="out", reuse="no"),  # type: ignore[arg-type]
            lambda: b["docs"].run(echo_id, into="out", strict="yes"),  # type: ignore[arg-type]
        ):
            with pytest.raises(LaceleafError) as exc:
                call()
            assert exc.value.code == "invalid_argument"
