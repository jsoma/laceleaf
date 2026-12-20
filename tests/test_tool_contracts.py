"""Contract tests: Catalog snapshots & read-only, Core projects/shadowing/reclaim/kinds,
and the thin `Bucket` / `Relation` shell over `SQLiteCatalog` + `Core`.
"""
from __future__ import annotations

import datetime
import gc
import json
import os
import shutil
import sqlite3
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from conftest import make_pdf

import laceleaf
from laceleaf.core.engine import (
    Core,
    check_drop,
    duckdb_ref,
    duckdb_schema,
    parse_relation_name,
    pin_inputs,
    project_search_chain,
    resolve_name,
)
from laceleaf.errors import LaceleafError
from laceleaf.sources.files import add_files as add_files_fn
from laceleaf.storage.catalog import SnapshotInfo
from laceleaf.storage.refs import CITE_REF, parse_chunk
from laceleaf.storage.shards import objects
from laceleaf.storage.sqlite import SQLiteCatalog
from laceleaf.units import Citation

# ---------------------------------------------------------------------------
# 1. Catalog snapshots, read-only dirs, and gone
# ---------------------------------------------------------------------------


def test_sqlite_catalog_list_snapshots_validation_and_idempotency(tmp_path: Path) -> None:
    cat = SQLiteCatalog(tmp_path / "b")
    core = Core(cat, tmp_path / "b")
    core.write_keyed("items", [{"id": 1, "name": "a"}], keys=["id"])

    with pytest.raises(LaceleafError) as exc_bad:
        core.snapshot("bad/name")
    assert exc_bad.value.code == "invalid_argument"

    core.snapshot("v1")
    snaps1 = cat.list_snapshots()
    assert len(snaps1) == 1
    s1 = snaps1[0]
    assert isinstance(s1, SnapshotInfo)
    assert s1.name == "v1"
    assert isinstance(s1.created, datetime.datetime) and s1.created.tzinfo is not None
    assert isinstance(s1.revision, int) and s1.revision > 0
    assert isinstance(s1.id, str) and len(s1.id) >= 16

    # Repeat with identical state is a no-op keeping original metadata.
    core.snapshot("v1")
    snaps2 = cat.list_snapshots()
    assert snaps2 == snaps1

    # Case-insensitive collision is rejected.
    with pytest.raises(LaceleafError) as exc_ci:
        core.snapshot("V1")
    assert exc_ci.value.code == "name_collision"

    # Mutate and attempt same name -> name_collision.
    core.write_keyed("items", [{"id": 2, "name": "b"}], keys=["id"])
    with pytest.raises(LaceleafError) as exc_diff:
        core.snapshot("v1")
    assert exc_diff.value.code == "name_collision"

    core.snapshot("v2")
    listed = core.snapshots()
    assert [s["name"] for s in listed] == ["v1", "v2"]
    assert set(listed[0]) == {"name", "created", "revision"}


def test_open_snapshot_read_only_dir_and_snapshot_gone(tmp_path: Path) -> None:
    root = tmp_path / "bucket"
    with laceleaf.open(root, create=True) as b:
        b.add_table("items", [{"id": 1, "val": "one"}], key="id")
        b.snapshot("s1")
        b.add_table("items", [{"id": 2, "val": "two"}], key="id")

    # Open snapshot on a chmod 0500 read-only bucket directory: must succeed without writing files.
    snap_handle = laceleaf.open(root, snapshot="s1")
    try:
        rows = snap_handle["items"].rows()
        assert [(r["id"], r["val"]) for r in rows] == [(1, "one")]
        with pytest.raises(LaceleafError):
            snap_handle.add_table("items", [{"id": 3, "val": "three"}], key="id")
    finally:
        snap_handle.close()

    # Verify chmod 0500 read-only directory open works cleanly without touching disk.
    os.chmod(root, 0o500)
    try:
        ro = laceleaf.open(root, snapshot="s1")
        try:
            assert [r["id"] for r in ro["items"].rows()] == [1]
        finally:
            ro.close()
    finally:
        os.chmod(root, 0o700)

    # Dropped and recreated snapshot invalidates an already-open snapshot handle.
    live_snap = laceleaf.open(root, snapshot="s1")
    try:
        assert [r["id"] for r in live_snap["items"].rows()] == [1]
        with laceleaf.open(root) as writer:
            writer.drop_snapshot("s1")
            writer.snapshot("s1")  # recreated with new id!
        with pytest.raises(LaceleafError) as exc_gone:
            live_snap["items"].rows()
        assert exc_gone.value.code == "gone"
    finally:
        live_snap.close()


# ---------------------------------------------------------------------------
# 2. Codex #7815 Public Handoff Smoke Test & Bucket/Relation Shell
# ---------------------------------------------------------------------------


def test_public_handoff_smoke_open_write_close_reopen_read(tmp_path: Path) -> None:
    root = tmp_path / "smoke"
    with laceleaf.open(root, create=True) as b:
        assert (root / "catalog.sqlite3").exists()
        assert not (root / "manifest.json").exists()
        rel = b.add_table(
            "docs",
            [{"id": "a", "title": "First", "score": 10}, {"id": "b", "title": "Second", "score": 20}],
            key="id",
        )
        assert rel.name == "docs"
        assert rel.summary.added == 2
        assert rel.summary.changed == 0
        assert "2 added" in str(rel.summary)
        assert b.names() == {"docs": "table"}
        assert b.names("table") == {"docs": "table"}
        assert b.names("view") == {}

    # Close and reopen without create=True, then read through b[name] and b.sql().
    with laceleaf.open(root) as b2:
        rows = b2["docs"].order("id").rows()
        assert [(r["id"], r["title"], r["score"]) for r in rows] == [("a", "First", 10), ("b", "Second", 20)]
        assert all(r["unit_ref"].startswith("docs:") for r in rows)
        filtered = b2["docs"].filter("score > 15").rows()
        assert [r["id"] for r in filtered] == ["b"]
        sql_rows = b2.sql("SELECT id, score FROM docs WHERE score >= ?", params=[10]).order("id").fetchall()
        assert sql_rows == [("a", 10), ("b", 20)]

    # Opening a non-existent directory with create=False fails cleanly.
    with pytest.raises(LaceleafError) as exc_missing:
        laceleaf.open(tmp_path / "does_not_exist")
    assert exc_missing.value.code == "bucket_not_found"


def test_add_table_input_coercion_sequence_and_delete(tmp_path: Path) -> None:
    root = tmp_path / "coerce"
    csv_path = tmp_path / "raw.csv"
    csv_path.write_text("code,amount\n00123,186400.50\n00456,12.00\n", encoding="utf-8")
    pq_path = tmp_path / "pq.parquet"
    pq.write_table(pa.table({"k": ["x", "y"], "n": [1, 2]}), pq_path)
    jsonl_path = tmp_path / "j.jsonl"
    jsonl_path.write_text(json.dumps({"k": "j1", "v": "ok"}) + "\n", encoding="utf-8")

    with laceleaf.open(root, create=True) as b:
        # Lossless CSV with infer_types=False preserves leading and trailing zeros.
        b.add_table("codes", csv_path, key="code", infer_types=False)
        code_rows = b["codes"].order("code").rows()
        assert [(r["code"], r["amount"]) for r in code_rows] == [("00123", "186400.50"), ("00456", "12.00")]

        # Parquet, JSONL, PyArrow Table, and DuckDBPyRelation inputs all work.
        b.add_table("from_pq", pq_path, key="k")
        b.add_table("from_jsonl", jsonl_path, key="k")
        b.add_table("from_arrow", pa.table({"id": [1, 2], "tag": ["p", "q"]}), key="id")
        duck_rel = duckdb.sql("SELECT 10 AS id, 'duck' AS tag")
        b.add_table("from_duck", duck_rel, key="id")
        assert len(b["from_pq"]) == 2
        assert len(b["from_jsonl"]) == 1
        assert len(b["from_arrow"]) == 2
        assert len(b["from_duck"]) == 1

        # Sequenced keyed table assigns monotonic IDs AND allows delete_rows.
        d1 = b.add_table("decisions", [{"note": "first"}, {"note": "second"}], key="decision_id", sequence="decision_id")
        assert list(d1.summary.assigned_ids) == [1, 2]
        del_sum = b.delete_rows("decisions", 1)
        assert del_sum.removed == 1
        d2 = b.add_table("decisions", [{"note": "third"}], key="decision_id", sequence="decision_id")
        assert list(d2.summary.assigned_ids) == [3]
        assert [(r["decision_id"], r["note"]) for r in b["decisions"].order("decision_id").rows()] == [
            (2, "second"),
            (3, "third"),
        ]


def test_bucket_views_citations_files_kind_and_gc(tmp_path: Path) -> None:
    root = tmp_path / "full"
    sample = tmp_path / "note.txt"
    sample.write_text("Alice met Bob in Albany.", encoding="utf-8")

    with laceleaf.open(root, create=True) as b:
        b.add_table("docs", [{"id": 1, "body": "Alice met Bob in Albany."}], key="id")
        doc_ref = b["docs"].rows()[0]["unit_ref"]
        c = b.cite(doc_ref, "Alice", field="body")
        assert isinstance(c, Citation)
        b.add_table("claims", [{"id": 1, "claim": "meeting", "cite": c}], key="id", types={"cite": Citation})

        # Views + b.names() public kinds including file_sources hiding internal relations.
        b.save_view("claim_view", "SELECT id, claim FROM claims")
        add_files_fn(b.core, "inbox", [sample])
        assert b.names() == {"docs": "table", "claims": "table", "claim_view": "view", "inbox": "collection"}
        assert b.names("collection") == {"inbox": "collection"}

        # Citation read, Relation.citations(), Relation.rows(), Relation.evidence.
        resolved = b.read(c)
        assert resolved.quote == "Alice"
        rows_res = b["claims"].rows(resolve_citations=True)
        assert isinstance(rows_res[0]["cite"], Citation)
        assert rows_res[0]["cite"].quote == "Alice"
        rows_raw = b["claims"].rows(resolve_citations=False)
        assert isinstance(rows_raw[0]["cite"], str)
        assert len(b["claims"].citations()) == 1
        assert len(b["claims"].evidence.rows()) == 1

        # Drop view and check dependency protection.
        with pytest.raises(LaceleafError) as exc_dep:
            b.drop("claims")
        assert exc_dep.value.code == "has_dependents"
        b.drop_view("claim_view")
        assert "claim_view" not in b.names()

        # GC reclaims unreferenced parts while preserving head and active reader pins.
        b.add_table("scratch", [{"id": 1, "v": "v1"}], key="id")
        b.snapshot("keep_v1")
        b.add_table("scratch", [{"id": 1, "v": "v2"}], key="id", mode="replace")
        b.add_table("scratch", [{"id": 1, "v": "v3"}], key="id", mode="replace")
        parts_before = list((root / "data" / "scratch").glob("*.parquet"))
        assert len(parts_before) == 2  # Only the snapshot and head remain.

        # Dropping the snapshot retires v1. An active reader protects v3.
        b.drop_snapshot("keep_v1")
        with b.core.catalog.read():
            b.add_table("scratch", [{"id": 1, "v": "v4"}], key="id", mode="replace")
            # Only v3 and v4 remain and neither can be reclaimed.
            gc_pinned = b.gc()
            assert gc_pinned.parts == 0
            assert len(list((root / "data" / "scratch").glob("*.parquet"))) == 2
        # After pin exits, v3 is now reclaimable, leaving only v4.
        gc_after = b.gc()
        assert gc_after.parts == 1
        assert len(list((root / "data" / "scratch").glob("*.parquet"))) == 1
        assert b["scratch"].rows()[0]["v"] == "v4"


# ---------------------------------------------------------------------------
# 3. Shared Project-Name Resolution & Atomic Shadowing Edge Rebinding
# ---------------------------------------------------------------------------


def test_project_name_parsing_and_multi_level_refs() -> None:
    assert parse_relation_name("docs") == (None, "docs")
    assert parse_relation_name("alice.names") == ("alice", "names")
    assert parse_relation_name("alice.housing.names") == ("alice.housing", "names")
    assert duckdb_schema(None) == "main"
    assert duckdb_schema("alice.housing") == "alice__housing"
    assert project_search_chain("alice.housing") == ("alice__housing", "alice", "main")

    with pytest.raises(LaceleafError) as exc_dunder:
        parse_relation_name("a__b.names")
    assert exc_dunder.value.code == "invalid_argument"

    with pytest.raises(LaceleafError) as exc_reserved:
        parse_relation_name("main.names")
    assert exc_reserved.value.code == "invalid_argument"

    chunk = parse_chunk("alice.housing.names:1~body:0-4.0")
    assert chunk is not None
    assert chunk.parent_ref == "alice.housing.names:1.0"
    assert CITE_REF.match("alice.housing.names:1.0#body:0-4")


def test_project_shadowing_atomic_view_rebind_and_cycle_rejection(tmp_path: Path) -> None:
    root = tmp_path / "proj_shadow"
    with laceleaf.open(root, create=True) as b:
        b.add_table("x", [{"id": 1, "src": "root"}], key="id")

        p = b.project("p")
        h = p.project("housing")
        assert p.name == "p"
        assert h.name == "p.housing"

        # DuckDB schemas exist immediately in information_schema.schemata.
        schemas = {r["schema_name"] for r in b.sql("SELECT schema_name FROM information_schema.schemata").rows()}
        assert "p" in schemas
        assert "p__housing" in schemas

        # Save view p.v before p.x exists -> resolves unqualified `x` to root `x`.
        b.save_view("p.v", "SELECT id, src FROM x")
        with b.core.catalog.read() as rev:
            assert rev.relations["p.v"].dependencies == ("x",)
            assert resolve_name(rev, "x", project="p") == "x"
            with pytest.raises(LaceleafError) as exc_drop_root:
                check_drop(rev.relations, "x")
            assert exc_drop_root.value.code == "has_dependents"

        assert [r["src"] for r in p.sql("SELECT src FROM v").rows()] == ["root"]
        assert [r["src"] for r in b["p.v"].rows()] == ["root"]

        # Cycle check: attempting to shadow `p.x` with a view reading `v` would form p.v <-> p.x cycle!
        with pytest.raises(LaceleafError) as exc_cycle:
            b.save_view("p.x", "SELECT id, src FROM v")
        assert exc_cycle.value.code == "invalid_argument"
        # p.v must remain cleanly bound to root `x`.
        with b.core.catalog.read() as rev:
            assert "p.x" not in rev.relations
            assert rev.relations["p.v"].dependencies == ("x",)

        # Now create `p.x` shadowing root `x`: `p.v` atomically rebinds to `p.x`!
        b.add_table("p.x", [{"id": 1, "src": "project_p"}], key="id")
        with b.core.catalog.read() as rev:
            assert rev.relations["p.v"].dependencies == ("p.x",)
            assert resolve_name(rev, "x", project="p") == "p.x"
            # Root `x` is no longer depended on by `p.v`, while `p.x` IS depended on by `p.v`!
            check_drop(rev.relations, "x")
            with pytest.raises(LaceleafError) as exc_drop_px:
                check_drop(rev.relations, "p.x")
            assert exc_drop_px.value.code == "has_dependents"

        # Project queries see p.x; explicit main.x and root queries still see root x!
        assert [r["src"] for r in p.sql("SELECT src FROM v").rows()] == ["project_p"]
        assert [r["src"] for r in p.sql("SELECT src FROM x").rows()] == ["project_p"]
        assert [r["src"] for r in p["x"].rows()] == ["project_p"]
        assert [r["src"] for r in p.sql("SELECT src FROM main.x").rows()] == ["root"]
        assert [r["src"] for r in b.sql("SELECT src FROM x").rows()] == ["root"]

        # Multi-level child `p.housing` inherits `p.x` first, then shadows independently with `p.housing.x`.
        b.save_view("p.housing.hv", "SELECT id, src FROM x")
        assert [r["src"] for r in h.sql("SELECT src FROM hv").rows()] == ["project_p"]
        b.add_table("p.housing.x", [{"id": 1, "src": "housing_child"}], key="id")
        assert [r["src"] for r in h.sql("SELECT src FROM hv").rows()] == ["housing_child"]
        assert [r["src"] for r in p.sql("SELECT src FROM v").rows()] == ["project_p"]
        assert [r["src"] for r in b.sql("SELECT src FROM x").rows()] == ["root"]

        # Incompatible schema shadow breaks descendant view and rolls back cleanly.
        c_proj = p.project("child_bad")
        b.save_view("p.child_bad.cv", "SELECT id, src FROM x")
        with pytest.raises(LaceleafError) as exc_bad_shadow:
            b.add_table("p.child_bad.x", [{"id": 1, "other": "no_src"}], key="id")
        assert exc_bad_shadow.value.code == "invalid_sql"
        assert [r["src"] for r in c_proj.sql("SELECT src FROM cv").rows()] == ["project_p"]


def test_snapshot_citation_isolation_csv_types_and_blob_gc(tmp_path: Path) -> None:
    root = tmp_path / "edge_cases"
    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("code,qty\n001,1.5\n", encoding="utf-8")
    good_csv1 = tmp_path / "g1.csv"
    good_csv1.write_text("code,qty\n001,10\n", encoding="utf-8")
    good_csv2 = tmp_path / "g2.csv"
    good_csv2.write_text("code,qty\n002,20\n", encoding="utf-8")
    f1 = tmp_path / "doc1.txt"
    f1.write_text("retained snapshot text", encoding="utf-8")
    f2 = tmp_path / "doc2.txt"
    f2.write_text("ephemeral text to gc", encoding="utf-8")

    with laceleaf.open(root, create=True) as b:
        # Strict CSV typing catches lossy "1.5" -> int and keeps leading zeros across subsequent CSV appends.
        with pytest.raises(LaceleafError) as exc_lossy:
            b.add_table("typed", bad_csv, key="code", types={"code": str, "qty": int})
        assert exc_lossy.value.code == "type_mismatch"
        b.add_table("typed", good_csv1, key="code", types={"code": str, "qty": int})
        b.add_table("typed", good_csv2, key="code")
        assert [(r["code"], r["qty"]) for r in b["typed"].order("code").rows()] == [("001", 10), ("002", 20)]

        # Snapshot citation isolation: snapshot handle reads citations as of snapshot even after head deletes them.
        b.add_table("docs", [{"id": 1, "body": "Keep this quote."}], key="id")
        uref = b["docs"].rows()[0]["unit_ref"]
        c = b.cite(uref, "Keep this")
        b.add_table("claims", [{"id": 1, "cite": c}], key="id", types={"cite": Citation})
        b.snapshot("with_cite")
        b.delete_rows("claims", 1)
        assert b["claims"].rows() == []

        with laceleaf.open(root, snapshot="with_cite") as snap:
            snap_rows = snap["claims"].rows(resolve_citations=True)
            assert len(snap_rows) == 1
            assert snap_rows[0]["cite"].quote == "Keep this"
            assert snap.read(c).quote == "Keep this"
            assert len(snap["claims"].citations()) == 1

        # Dropping a file collection + gc() reclaims unreferenced blobs while preserving snapshot blobs.
        add_files_fn(b.core, "keep_files", [f1])
        b.snapshot("has_f1")
        add_files_fn(b.core, "drop_files", [f2])
        assert len(list(objects(root / "blobs"))) == 2
        # Dotfile page-cache staging file must NOT be deleted by gc().
        pages_dir = root / "cache" / "pages"
        pages_dir.mkdir(parents=True, exist_ok=True)
        staged_png = pages_dir / ".deadbeef_p1_d150.png.abc.tmp"
        staged_png.write_bytes(b"wip")
        orphan_png = pages_dir / "deadbeef_p1_d150.png"
        orphan_png.write_bytes(b"old")
        b.drop("drop_files")
        assert "drop_files" not in b.names()
        gc_res = b.gc()
        assert gc_res.blobs == 1
        assert gc_res.pages == 1
        assert staged_png.exists()
        assert not orphan_png.exists()
        assert len([p for p in objects(root / "blobs") if not p.name.startswith(".")]) == 1


def test_self_audit_regressions_view_search_path_sql_citations_and_coercion(tmp_path: Path) -> None:
    root = tmp_path / "audit_reg"
    seq_csv = tmp_path / "seq.csv"
    seq_csv.write_text("note\nalpha\nbeta\n", encoding="utf-8")

    with laceleaf.open(root, create=True) as b:
        # Blocker #1: project view bound to p.x MUST read p.x even when queried from root `main` or another project!
        b.add_table("x", [{"id": 1, "src": "root"}], key="id")
        p = b.project("p")
        h = p.project("housing")
        bob = b.project("bob")
        b.add_table("p.x", [{"id": 1, "src": "project_p"}], key="id")
        b.add_table("bob.x", [{"id": 1, "src": "project_bob"}], key="id")
        b.save_view("p.housing.hv", "SELECT id, src FROM x")
        # Query p__housing.hv from root `main` -> MUST return "project_p", NOT "root"!
        assert [r["src"] for r in b.sql("SELECT src FROM p__housing.hv").rows()] == ["project_p"]
        # Query p__housing.hv from `bob`'s search_path -> MUST return "project_p", NOT "project_bob"!
        assert [r["src"] for r in bob.sql("SELECT src FROM p__housing.hv").rows()] == ["project_p"]

        # Blocker #8: case-insensitive project name collision rejected.
        with pytest.raises(LaceleafError) as exc_proj_ci:
            b.project("P")
        assert exc_proj_ci.value.code == "name_collision"

        # Blocker #7: CSV omitting sequence column + empty typed Arrow table + Citation rejected in str column.
        b.add_table("seq_t", seq_csv, key="seq_id", sequence="seq_id")
        assert len(b["seq_t"]) == 2
        empty_arrow = pa.table({"id": pa.array([], type=pa.int64()), "when": pa.array([], type=pa.date32())})
        b.add_table("typed_empty", empty_arrow, key="id")
        with b.core._read_rev() as rev:
            assert dict(rev.relations["typed_empty"].schema) == {"id": "BIGINT", "when": "DATE"}
        uref = b["x"].rows()[0]["unit_ref"]
        c = b.cite(uref, "root", field="src")
        with pytest.raises(LaceleafError) as exc_bad_cite_col:
            b.add_table("str_only", [{"id": 1, "text": c}], key="id", types={"text": str})
        assert exc_bad_cite_col.value.code == "invalid_argument"

        # Blocker #6: b.sql(...).citations() and view .rows() resolve citations properly.
        b.add_table("claims", [{"id": 1, "cite": c}], key="id", types={"cite": Citation})
        b.save_view("claims_v", "SELECT id, cite FROM claims")
        assert isinstance(b["claims_v"].rows()[0]["cite"], Citation)
        assert len(b.sql("SELECT * FROM claims").citations()) == 1
        assert len(b["claims"].filter("id = 1").project("unit_ref").citations()) == 1
        with pytest.raises(LaceleafError) as exc_no_ev:
            _ = b["x"].filter("id = 1").evidence
        assert exc_no_ev.value.code == "invalid_argument"

        # Blocker #9: cross-connection tables= works across snapshots + create=True with snapshot= rejected.
        b.snapshot("snap_a")
        b.add_table("x", [{"id": 1, "src": "root_v2"}], key="id", mode="replace")
        with pytest.raises(LaceleafError) as exc_cs:
            laceleaf.open(root, create=True, snapshot="snap_a")
        assert exc_cs.value.code == "invalid_argument"

        with laceleaf.open(root, snapshot="snap_a") as snap:
            # Blocker #2: snap.cite() reads snapshot state ("root"), NOT head ("root_v2")!
            snap_ref = snap["x"].rows()[0]["unit_ref"]
            assert snap.cite(snap_ref, "root", field="src").quote == "root"
            joined = b.sql(
                "SELECT cur.src AS cur_src, old.src AS old_src FROM x cur JOIN old_x old ON cur.id = old.id",
                tables={"old_x": snap["x"]},
            ).rows()
            assert joined == [{"cur_src": "root_v2", "old_src": "root"}]

    # Blocker #9: closed bucket refuses cite/read/__getitem__, marks core._closed (#7871), and clears handle.con.
    b_closed = laceleaf.open(root)
    rel_before_close = b_closed["x"]
    from laceleaf.storage.handles import _meta

    handle_before_close = _meta(rel_before_close).rev_handle
    assert handle_before_close is not None and handle_before_close.con is not None
    assert b_closed.core._closed is False
    b_closed.close()
    assert b_closed.core._closed is True
    assert handle_before_close.con is None
    for call in (lambda: b_closed["x"], lambda: b_closed.cite(uref, "root"), lambda: b_closed.read(c)):
        with pytest.raises(LaceleafError) as exc_closed:
            call()
        assert exc_closed.value.code == "closed"


def test_7818_lazy_relation_pin_reclaim_and_no_leaked_handles(tmp_path: Path) -> None:
    root = tmp_path / "lazy_pin"
    with laceleaf.open(root, create=True) as writer, laceleaf.open(root) as reader:
        writer.add_table("awards", [{"id": 1, "amount": 100}], key="id")
        pending = reader.sql("SELECT amount FROM awards")
        # Derived lazy relation keeps the pin alive even after dropping `pending`.
        filtered = pending.filter("amount > 50")
        del pending
        gc.collect()

        # Dropping and GC'ing while `filtered` is alive MUST NOT delete its pinned Parquet part.
        writer.drop("awards")
        gc_while_pinned = writer.gc()
        assert gc_while_pinned.parts == 0
        assert filtered.fetchall() == [(100,)]

        # Releasing the lazy Relation releases both the DuckDB connection and the catalog pin,
        # allowing GC to reclaim immediately even while `reader` remains open!
        del filtered
        gc.collect()
        assert len(reader._live_handles) == 0
        gc_after_release = writer.gc()
        assert gc_after_release.parts == 1

        # Five writes with every returned Relation discarded must not accumulate stale connections or pins.
        for i in range(5):
            writer.add_table("churn", [{"id": i, "v": i}], key="id")
        gc.collect()
        assert len(writer._live_handles) == 0
        assert list((root / "pins").iterdir()) == []


def test_7818_sequenced_add_table_rejects_declared_text_id(tmp_path: Path) -> None:
    with laceleaf.open(tmp_path / "seq_text", create=True) as b:
        with pytest.raises(LaceleafError, match="integer") as exc_pop:
            b.add_table(
                "decisions", [{"verdict": "a"}], key="decision_id", sequence="decision_id", types={"decision_id": str}
            )
        assert exc_pop.value.code == "type_mismatch"
        assert "decisions" not in b.names()

        with pytest.raises(LaceleafError, match="integer") as exc_empty:
            b.add_table(
                "decisions",
                [],
                key="decision_id",
                sequence="decision_id",
                types={"decision_id": str, "verdict": str},
            )
        assert exc_empty.value.code == "type_mismatch"
        assert "decisions" not in b.names()


def test_7821_readonly_dir_refuses_stale_immutable_fallback_when_wal_nonempty(tmp_path: Path) -> None:
    src = tmp_path / "src_bucket"
    with laceleaf.open(src, create=True) as b:
        b.add_table("items", [{"id": 1, "v": "v1"}], key="id")
        b.snapshot("s1")

    # Hold a reader connection open while writing a new commit + snapshot so SQLite keeps the update in -wal.
    hold = sqlite3.connect(src / "catalog.sqlite3")
    try:
        hold.execute("BEGIN")
        hold.execute("SELECT revision FROM head").fetchone()
        with laceleaf.open(src) as b:
            b.add_table("items", [{"id": 2, "v": "v2"}], key="id")
            b.drop_snapshot("s1")
            b.snapshot("s2")
        wal = src / "catalog.sqlite3-wal"
        assert wal.exists() and wal.stat().st_size > 0
        # Copy quiesced files (without -shm) into a chmod 0500 read-only directory.
        ro_copy = tmp_path / "ro_wal_copy"
        ro_copy.mkdir()
        shutil.copy2(src / "catalog.sqlite3", ro_copy / "catalog.sqlite3")
        shutil.copy2(wal, ro_copy / "catalog.sqlite3-wal")
        shutil.copytree(src / "data", ro_copy / "data")
    finally:
        hold.close()

    os.chmod(ro_copy, 0o500)
    try:
        # Must raise explicit read_only error instead of silently reading stale pre-WAL snapshot s1 or missing s2!
        with pytest.raises(LaceleafError) as exc_s2:
            laceleaf.open(ro_copy, snapshot="s2")
        assert exc_s2.value.code == "read_only"

        with pytest.raises(LaceleafError) as exc_s1:
            laceleaf.open(ro_copy, snapshot="s1")
        assert exc_s1.value.code == "read_only"
    finally:
        os.chmod(ro_copy, 0o700)


def test_7824_snapshot_lazy_relation_survives_drop_snapshot_and_gc(tmp_path: Path) -> None:
    root = tmp_path / "snap_pin"
    with laceleaf.open(root, create=True) as writer:
        writer.add_table("awards", [{"id": 1, "amount": 100}], key="id")
        writer.snapshot("s")
        with laceleaf.open(root, snapshot="s") as snap:
            pending = snap.sql("SELECT amount FROM awards")
            # Drop the table, drop the snapshot, and run GC while `pending` is alive.
            writer.drop("awards")
            writer.drop_snapshot("s")
            assert writer.gc().parts == 0

            # Already-bound lazy result still finishes against its pinned revision!
            assert pending.fetchall() == [(100,)]
            # New queries on the dropped snapshot fail with gone (and leak no pin).
            with pytest.raises(LaceleafError) as exc_gone:
                snap.sql("SELECT amount FROM awards")
            assert exc_gone.value.code == "gone"

            # Releasing `pending` frees its pin so GC reclaims immediately while `snap` is still open.
            del pending
            gc.collect()
            assert writer.gc().parts == 1
            assert list((root / "pins").iterdir()) == []


def test_7829_readonly_reader_lock_holds_shared_flock_until_relation_released(tmp_path: Path) -> None:
    root = tmp_path / "perm_reader"
    with laceleaf.open(root, create=True) as writer:
        writer.add_table("awards", [{"id": 1, "amount": 100}], key="id")
        writer.snapshot("s")

        # Case 1: reader.lock is 0400 while binding a snapshot query (Codex #7829 repro).
        lock_file = root / "reader.lock"
        os.chmod(lock_file, 0o400)
        try:
            snap = laceleaf.open(root, snapshot="s")
            pending = snap.sql("SELECT amount FROM awards")
        finally:
            os.chmod(lock_file, 0o600)

        try:
            writer.drop("awards")
            writer.drop_snapshot("s")
            assert writer.gc().parts == 0
            assert pending.fetchall() == [(100,)]
            del pending
            gc.collect()
            assert writer.gc().parts == 1
        finally:
            snap.close()

        # Case 2: entire bucket + pins/ is chmod 0500 (zero pin files possible -> holds LOCK_SH on reader.lock).
        writer.add_table("awards", [{"id": 2, "amount": 200}], key="id")
        writer.snapshot("s2")
        pins_dir = root / "pins"
        os.chmod(pins_dir, 0o500)
        os.chmod(root, 0o500)
        try:
            snap2 = laceleaf.open(root, snapshot="s2")
            pending2 = snap2.sql("SELECT amount FROM awards")
            assert list(pins_dir.iterdir()) == []
        finally:
            os.chmod(root, 0o700)
            os.chmod(pins_dir, 0o700)

        try:
            # Writer commits drops while LOCK_SH is held; gc() skips deletion until pending2 is released.
            writer.drop("awards")
            writer.drop_snapshot("s2")
            assert writer.gc().parts == 0
            assert pending2.fetchall() == [(200,)]
            del pending2
            gc.collect()
            assert writer.gc().parts == 1
        finally:
            snap2.close()

    # Case 3: stripped read-only copy without reader.lock refuses an unprotected read explicitly.
    stripped = tmp_path / "stripped_ro"
    stripped.mkdir()
    with laceleaf.open(tmp_path / "src_strip", create=True) as src:
        src.add_table("t", [{"id": 1}], key="id")
        src.snapshot("s0")
    shutil.copy2(tmp_path / "src_strip" / "catalog.sqlite3", stripped / "catalog.sqlite3")
    shutil.copytree(tmp_path / "src_strip" / "data", stripped / "data")
    os.chmod(stripped, 0o500)
    try:
        ro = laceleaf.open(stripped, snapshot="s0")
        try:
            with pytest.raises(LaceleafError) as exc_nolock:
                ro["t"].rows()
            assert exc_nolock.value.code == "read_only"
        finally:
            ro.close()
    finally:
        os.chmod(stripped, 0o700)


# ---------------------------------------------------------------------------
# 4. Phase 4.0b Follow-Up Contract Tests (B1 #7859, B2 #7851, C1/C2/C3, #7867)
# ---------------------------------------------------------------------------


def test_phase4_0b_delete_rows_on_files_policy(tmp_path: Path) -> None:
    root = tmp_path / "files_del"
    with laceleaf.open(root, create=True) as b:
        b.core.write_files(
            "_files__docs",
            [
                {"file": "a.txt", "sha256": "sha_a", "blob": "sha_a.txt", "scope": "s1"},
                {"file": "b.txt", "sha256": "sha_b", "blob": "sha_b.txt", "scope": "s1"},
            ],
        )
        before = {r["file"]: r for r in b.core.query_rows('SELECT * FROM "_files__docs"')}
        rev_before = b.catalog.head_revision()

        summary = b.core.delete_rows("_files__docs", keys=["a.txt"])
        assert summary.removed == 1
        assert summary.unchanged == 1
        assert b.catalog.head_revision() == rev_before + 1

        with b.core.catalog.read() as rev:
            assert rev.relations["_files__docs"].policy == "files"
        after = {r["file"]: r for r in b.core.query_rows('SELECT * FROM "_files__docs"')}
        assert list(after) == ["b.txt"]
        assert after["b.txt"]["unit_ref"] == before["b.txt"]["unit_ref"]


def test_phase4_0b_write_files_rekey_delete_keys_scope_retag_and_meta_extra(tmp_path: Path) -> None:
    root = tmp_path / "files_atomic"
    with laceleaf.open(root, create=True) as b:
        b.core.write_files(
            "_files__docs",
            [
                {"file": "a.txt", "sha256": "sha_a", "blob": "sha_a.txt", "scope": "s1"},
                {"file": "b.txt", "sha256": "sha_b", "blob": "sha_b.txt", "scope": "s1"},
                {"file": "c.txt", "sha256": "sha_c", "blob": "sha_c.txt", "scope": "s1"},
            ],
        )
        before = {r["file"]: r for r in b.core.query_rows('SELECT * FROM "_files__docs"')}
        rev1 = b.catalog.head_revision()

        # Single atomic write: rekey a->renamed_a (same sha), scope-only retag b, delete c, persist meta_extra.
        s = b.core.write_files(
            "_files__docs",
            [
                {"file": "renamed_a.txt", "sha256": "sha_a", "blob": "sha_a.txt", "scope": "s2"},
                {"file": "b.txt", "sha256": "sha_b", "blob": "sha_b.txt", "scope": "s2"},
            ],
            rekey={"a.txt": "renamed_a.txt"},
            delete_keys=["c.txt"],
            meta_extra={"scopes": {"s2": "/tmp/folder"}},
        )
        assert b.catalog.head_revision() == rev1 + 1
        assert s.removed == 1

        after = {r["file"]: r for r in b.core.query_rows('SELECT * FROM "_files__docs"')}
        assert set(after) == {"renamed_a.txt", "b.txt"}
        # Same-bytes rekey keeps exact unit_ref (no revision bump).
        assert after["renamed_a.txt"]["unit_ref"] == before["a.txt"]["unit_ref"]
        assert after["renamed_a.txt"]["scope"] == "s2"
        # Scope-only retag updates scope while keeping exact unit_ref (no revision bump).
        assert after["b.txt"]["unit_ref"] == before["b.txt"]["unit_ref"]
        assert after["b.txt"]["scope"] == "s2"
        with b.core.catalog.read() as rev:
            desc = rev.relations["_files__docs"]
            assert desc.meta["scopes"] == {"s2": "/tmp/folder"}
            parts_before_meta = desc.parts

        # Rekey with changed bytes inherits entity base AND bumps revision.
        b.core.write_files(
            "_files__docs",
            [{"file": "edited_a.txt", "sha256": "sha_a_v2", "blob": "sha_a_v2.txt", "scope": "s2"}],
            rekey={"renamed_a.txt": "edited_a.txt"},
        )
        after_edit = {r["file"]: r for r in b.core.query_rows('SELECT * FROM "_files__docs"')}
        assert "renamed_a.txt" not in after_edit
        assert after_edit["edited_a.txt"]["unit_ref"] != before["a.txt"]["unit_ref"]
        assert after_edit["edited_a.txt"]["unit_ref"].split(".", 1)[0] == before["a.txt"]["unit_ref"].split(".", 1)[0]

        # Rekey swap (edited_a <-> b) in a single write keeps both live with swapped unit_refs.
        ref_ea = after_edit["edited_a.txt"]["unit_ref"]
        ref_b = after_edit["b.txt"]["unit_ref"]
        b.core.write_files(
            "_files__docs",
            [
                {"file": "b.txt", "sha256": "sha_a_v2", "blob": "sha_a_v2.txt", "scope": "s2"},
                {"file": "edited_a.txt", "sha256": "sha_b", "blob": "sha_b.txt", "scope": "s2"},
            ],
            rekey={"edited_a.txt": "b.txt", "b.txt": "edited_a.txt"},
        )
        after_swap = {r["file"]: r for r in b.core.query_rows('SELECT * FROM "_files__docs"')}
        assert after_swap["b.txt"]["unit_ref"] == ref_ea
        assert after_swap["edited_a.txt"]["unit_ref"] == ref_b

        # meta_extra updates descriptor meta even when no rows changed, without writing an extra part.
        with b.core.catalog.read() as rev:
            parts_pre = rev.relations["_files__docs"].parts
        rev_pre_meta = b.catalog.head_revision()
        b.core.write_files("_files__docs", [], meta_extra={"scopes": {"s3": "/other"}})
        assert b.catalog.head_revision() == rev_pre_meta + 1
        with b.core.catalog.read() as rev:
            assert rev.relations["_files__docs"].meta["scopes"] == {"s3": "/other"}
            assert rev.relations["_files__docs"].parts == parts_pre
            assert len(parts_before_meta) >= 2

        # Identical meta_extra + no row changes is a pure no-op (no revision bump).
        rev_same = b.catalog.head_revision()
        b.core.write_files("_files__docs", [], meta_extra={"scopes": {"s3": "/other"}})
        assert b.catalog.head_revision() == rev_same


def test_phase4_0b_infer_types_struct_casing_lists_and_fixed_size_list(tmp_path: Path) -> None:
    root = tmp_path / "types_40b"
    with laceleaf.open(root, create=True) as b:
        # 1. Explicit STRUCT preserves field-name casing.
        b.add_table(
            "structs",
            [{"id": 1, "meta": {"firstName": "Alice", "itemCount": 7}}],
            key="id",
            types={"meta": "STRUCT(firstName VARCHAR, itemCount BIGINT)"},
        )
        with b.core.catalog.read() as rev:
            schema_map = dict(rev.relations["structs"].schema)
            assert "firstName" in schema_map["meta"] and "itemCount" in schema_map["meta"]
        assert b["structs"].rows()[0]["meta"] == {"firstName": "Alice", "itemCount": 7}

        # 2. Inferred list columns become <elem_type>[] instead of VARCHAR.
        b.add_table(
            "vecs",
            [
                {"id": 1, "floats": [1.0, 2.5], "ints": [1, 2], "strs": ["a", "b"], "bools": [True, False]},
                {"id": 2, "floats": None, "ints": [3], "strs": [], "bools": [False]},
            ],
            key="id",
        )
        with b.core.catalog.read() as rev:
            vschema = dict(rev.relations["vecs"].schema)
            assert vschema["floats"] == "DOUBLE[]"
            assert vschema["ints"] == "BIGINT[]"
            assert vschema["strs"] == "VARCHAR[]"
            assert vschema["bools"] == "BOOLEAN[]"
        rows = b["vecs"].order("id").rows()
        assert rows[0]["floats"] == [1.0, 2.5]
        assert rows[0]["ints"] == [1, 2]

        # 3. Arrow FixedSizeList -> FLOAT[3] and Arrow Struct preserves field casing + embedded quotes (#7880).
        arrow_tbl = pa.table(
            {
                "id": pa.array([1, 2], type=pa.int64()),
                "emb": pa.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], type=pa.list_(pa.float32(), 3)),
                "info": pa.array(
                    [{"camelKey": "x", 'an"alias': 10}, {"camelKey": "y", 'an"alias': 20}],
                    type=pa.struct([("camelKey", pa.string()), ('an"alias', pa.int64())]),
                ),
            }
        )
        b.add_table("emb_tbl", arrow_tbl, key="id")
        with b.core.catalog.read() as rev:
            eschema = dict(rev.relations["emb_tbl"].schema)
            assert eschema["emb"] == "FLOAT[3]"
            assert "camelKey" in eschema["info"]
            assert '"an""alias"' in eschema["info"]
        erows = b["emb_tbl"].order("id").rows()
        assert list(erows[0]["emb"]) == [1.0, 2.0, 3.0]
        assert erows[0]["info"] == {"camelKey": "x", 'an"alias': 10}
        assert erows[1]["info"] == {"camelKey": "y", 'an"alias': 20}


def test_phase4_0b_relation_import_optional_and_rows_bool_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    root = tmp_path / "opt_deps"
    with laceleaf.open(root, create=True) as b:
        b.add_table("t", [{"id": 1, "name": "a"}], key="id")
        rel = b["t"]

        with monkeypatch.context() as m:
            m.setitem(sys.modules, "pandas", None)
            for meth in ("df", "fetchdf", "to_df"):
                with pytest.raises(LaceleafError) as exc_pd:
                    getattr(rel, meth)()
                assert exc_pd.value.code == "missing_dependency"
                assert "pandas" in str(exc_pd.value)

        with monkeypatch.context() as m:
            m.setitem(sys.modules, "polars", None)
            with pytest.raises(LaceleafError) as exc_pl:
                rel.pl()
            assert exc_pl.value.code == "missing_dependency"
            assert "polars" in str(exc_pl.value)

        for bad in (1, 0, "true", None):
            with pytest.raises(LaceleafError) as exc_bool:
                rel.rows(resolve_citations=bad)  # type: ignore[arg-type]
            assert exc_bool.value.code == "invalid_argument"


def test_phase4_0b_relation_filter_params_and_validation(tmp_path: Path) -> None:
    root = tmp_path / "filter_params"
    with laceleaf.open(root, create=True) as b:
        b.add_table(
            "t",
            [
                {"id": 1, "tag": "a", "score": 10},
                {"id": 2, "tag": "b", "score": 20},
                {"id": 3, "tag": "b", "score": 5},
            ],
            key="id",
        )
        assert [r["id"] for r in b["t"].filter("id = ?", params=[1]).rows()] == [1]
        assert [r["id"] for r in b["t"].filter("id = $x", params={"x": 2}).rows()] == [2]
        chained = b["t"].filter("score >= ?", params=[10]).filter("tag = $tag", params={"tag": "b"}).rows()
        assert [r["id"] for r in chained] == [2]

        for bad_params in ("1", b"1", 123):
            with pytest.raises(LaceleafError) as exc_p:
                b["t"].filter("id = ?", params=bad_params)
            assert exc_p.value.code == "invalid_argument"

        for bad_expr in ("1=1; DROP TABLE t", "1=1) UNION SELECT 'x', 99, 'z', 0 --"):
            with pytest.raises(LaceleafError) as exc_sql:
                b["t"].filter(bad_expr, params=[])
            assert exc_sql.value.code == "invalid_sql"


def test_phase4_0b_shared_cursor_join_set_ops_and_table_isolation(tmp_path: Path) -> None:
    root = tmp_path / "shared_cur"
    with laceleaf.open(root, create=True) as b:
        b.add_table("docs", [{"id": 1, "title": "one"}, {"id": 2, "title": "two"}], key="id")
        b.add_table("other", [{"id": 2, "title": "two"}, {"id": 3, "title": "three"}], key="id")

        # Self-join and filtered-join at same revision share one DuckDB cursor.
        self_joined = b["docs"].join(b["docs"], "id").order("id").fetchall()
        assert len(self_joined) == 2
        h = b["docs"].filter("id = ?", params=[1])
        h_joined = b["docs"].join(h, "id").fetchall()
        assert len(h_joined) == 1

        # Set operations wrap and return Relation instances.
        a_ids = b["docs"].project("id")
        b_ids = b["other"].project("id")
        u = a_ids.union(b_ids)
        i = a_ids.intersect(b_ids)
        e = a_ids.except_(b_ids)
        assert sorted(r["id"] for r in u.rows()) == [1, 2, 2, 3]
        assert [r["id"] for r in i.rows()] == [2]
        assert [r["id"] for r in e.rows()] == [1]

        # Snapshot bucket self-join also shares cursor.
        b.snapshot("s1")
        with laceleaf.open(root, snapshot="s1") as snap:
            assert len(snap["docs"].join(snap["docs"], "id").fetchall()) == 2

        # b.sql(..., tables=...) does not leak temporary aliases onto shared cursor.
        ext_rows = b.sql("SELECT id FROM ext", tables={"ext": b["other"]}).order("id").rows()
        assert [r["id"] for r in ext_rows] == [2, 3]
        with pytest.raises(LaceleafError) as exc_noleak:
            b.sql("SELECT id FROM ext")
        assert exc_noleak.value.code == "invalid_sql"

        # Releasing derived relations still cleans up handles cleanly.
        # A held error keeps its relation open on Python 3.12, so drop it too.
        del self_joined, h, h_joined, a_ids, b_ids, u, i, e, exc_noleak
        gc.collect()
        assert len(b._live_handles) == 0


def test_phase4_0b_attachments_metadata_coexistence_explain_and_save_view_noop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import laceleaf.bucket as bucket_mod
    from laceleaf.storage.catalog import RelationDescriptor

    root = tmp_path / "att_view"
    with laceleaf.open(root, create=True) as b:
        b.add_table("docs", [{"id": 1, "body": "hello"}], key="id")

        # Seed empty-schema _laceleaf_attachments & _laceleaf_remote_meta descriptors.
        with b.core.catalog.write() as tx:
            tx.set_relation(
                RelationDescriptor(
                    name="_laceleaf_attachments",
                    schema=(),
                    policy="keyed",
                    parts=(),
                    keys=(),
                    meta={"internal": True, "attachments": {"upstream": {"url": "file:///x", "edition": "ed1"}}},
                )
            )
            tx.set_relation(
                RelationDescriptor(
                    name="_laceleaf_remote_meta",
                    schema=(),
                    policy="keyed",
                    parts=(),
                    keys=(),
                    meta={"internal": True},
                )
            )

        # save_view succeeds with empty-schema _laceleaf_* metadata descriptors present.
        b.save_view("doc_ids", "SELECT id FROM docs")
        rev_after_view = b.catalog.head_revision()

        # Unchanged save_view is a true no-op that does NOT bump head_revision (#7867).
        b.save_view("doc_ids", "SELECT id FROM docs")
        assert b.catalog.head_revision() == rev_after_view
        b.save_view("doc_ids", "SELECT id FROM docs;  ")
        assert b.catalog.head_revision() == rev_after_view

        # Changed view SQL DOES bump head_revision.
        b.save_view("doc_ids", "SELECT id, body FROM docs")
        assert b.catalog.head_revision() == rev_after_view + 1

        # Case-insensitive collision with attached alias raises name_collision.
        for colliding in ("upstream", "Upstream"):
            with pytest.raises(LaceleafError) as exc_col:
                b.add_table(colliding, [{"id": 1}], key="id")
            assert exc_col.value.code == "name_collision"

        # Bucket._run_select invokes attach.explain(self.core, clean_sql) on duckdb.Error.
        def fake_explain(core: object, query: str) -> None:
            if "upstream." in query:
                raise LaceleafError("unreachable", "upstream edition is offline")

        monkeypatch.setattr(bucket_mod.attach, "explain", fake_explain)
        with pytest.raises(LaceleafError) as exc_att:
            b.sql("SELECT * FROM upstream.docs")
        assert exc_att.value.code == "unreachable"


def _assert_all_live_unit_refs_distinct(b: laceleaf.Bucket) -> None:
    with b.core.catalog.read() as rev:
        for rel_name, desc in rev.relations.items():
            if desc.policy == "view" or not desc.schema:
                continue
            rows = b.core.query_rows(f"SELECT unit_ref FROM {duckdb_ref(rel_name)}")
            refs = [r["unit_ref"] for r in rows]
            assert len(refs) == len(set(refs)), f"duplicate unit_ref in {rel_name!r}: {refs}"


def test_7877_rekey_vacated_source_replacement_and_project_qualified_update_unit_refs(tmp_path: Path) -> None:
    root = tmp_path / "identity_7877"
    with laceleaf.open(root, create=True) as b:
        # 1. Rekey a->b while writing a new row at vacated source `a` with IDENTICAL bytes:
        #    b must inherit a's unit_ref, and a must get a fresh distinct unit_ref.
        b.core.write_files(
            "_files__docs",
            [{"file": "a.txt", "sha256": "sha_a", "blob": "sha_a.txt", "scope": "s1"}],
        )
        orig_a_ref = b.core.query_rows('SELECT unit_ref FROM "_files__docs"')[0]["unit_ref"]
        _assert_all_live_unit_refs_distinct(b)

        b.core.write_files(
            "_files__docs",
            [
                {"file": "b.txt", "sha256": "sha_a", "blob": "sha_a.txt", "scope": "s1"},
                {"file": "a.txt", "sha256": "sha_a", "blob": "sha_a.txt", "scope": "s1"},
            ],
            rekey={"a.txt": "b.txt"},
        )
        after_same = {r["file"]: r["unit_ref"] for r in b.core.query_rows('SELECT file, unit_ref FROM "_files__docs"')}
        assert after_same["b.txt"] == orig_a_ref
        assert after_same["a.txt"] != orig_a_ref
        _assert_all_live_unit_refs_distinct(b)

        # 2. Rekey b->c while writing a replacement row at vacated source `b` with CHANGED bytes:
        #    c inherits b's unit_ref, and b gets a fresh distinct unit_ref (NOT a revision bump of c).
        b.core.write_files(
            "_files__docs",
            [
                {"file": "c.txt", "sha256": "sha_a", "blob": "sha_a.txt", "scope": "s1"},
                {"file": "b.txt", "sha256": "sha_new_b", "blob": "sha_new_b.txt", "scope": "s1"},
            ],
            rekey={"b.txt": "c.txt"},
        )
        after_diff = {r["file"]: r["unit_ref"] for r in b.core.query_rows('SELECT file, unit_ref FROM "_files__docs"')}
        assert after_diff["c.txt"] == orig_a_ref
        assert after_diff["b.txt"] != orig_a_ref
        assert after_diff["b.txt"].rpartition(".")[0] != orig_a_ref.rpartition(".")[0]
        _assert_all_live_unit_refs_distinct(b)

        # 3. Swap rekey (a <-> b) in a single write preserves swapped identities without colliding.
        ref_a_pre, ref_b_pre = after_diff["a.txt"], after_diff["b.txt"]
        b.core.write_files(
            "_files__docs",
            [
                {"file": "b.txt", "sha256": "sha_a", "blob": "sha_a.txt", "scope": "s1"},
                {"file": "a.txt", "sha256": "sha_new_b", "blob": "sha_new_b.txt", "scope": "s1"},
            ],
            rekey={"a.txt": "b.txt", "b.txt": "a.txt"},
        )
        after_swap = {r["file"]: r["unit_ref"] for r in b.core.query_rows('SELECT file, unit_ref FROM "_files__docs"')}
        assert after_swap["b.txt"] == ref_a_pre
        assert after_swap["a.txt"] == ref_b_pre
        _assert_all_live_unit_refs_distinct(b)

        # 4. Project-qualified keyed updates preserve full `<project>.<table>:<id>` prefix (not `<project>.<rev>`).
        desk = b.project("desk")
        b.add_table("desk.awards", [{"id": 1, "amount": 100}, {"id": 2, "amount": 200}], key="id")
        pre_awards = {r["id"]: r["unit_ref"] for r in desk["awards"].rows()}
        assert pre_awards[1].startswith("desk.awards:") and pre_awards[2].startswith("desk.awards:")
        _assert_all_live_unit_refs_distinct(b)

        b.add_table("desk.awards", [{"id": 1, "amount": 150}, {"id": 2, "amount": 250}], key="id")
        post_awards = {r["id"]: r["unit_ref"] for r in desk["awards"].rows()}
        assert post_awards[1] != post_awards[2]
        assert post_awards[1].rpartition(".")[0] == pre_awards[1].rpartition(".")[0]
        assert post_awards[2].rpartition(".")[0] == pre_awards[2].rpartition(".")[0]
        assert post_awards[1] != pre_awards[1] and post_awards[2] != pre_awards[2]
        _assert_all_live_unit_refs_distinct(b)

        # 5. Nested project + project-qualified rekey with changed bytes + keyed + derived all stay distinct.
        sub = desk.project("sub")
        b.add_table("desk.sub.items", [{"id": 1, "v": "a"}, {"id": 2, "v": "b"}], key="id")
        pre_sub = {r["id"]: r["unit_ref"] for r in sub["items"].rows()}
        b.add_table("desk.sub.items", [{"id": 1, "v": "a2"}, {"id": 2, "v": "b2"}], key="id")
        post_sub = {r["id"]: r["unit_ref"] for r in sub["items"].rows()}
        assert post_sub[1] != post_sub[2]
        assert post_sub[1].rpartition(".")[0] == pre_sub[1].rpartition(".")[0]
        assert post_sub[2].rpartition(".")[0] == pre_sub[2].rpartition(".")[0]

        b.core.write_files(
            "desk.reports",
            [
                {"file": "r1.txt", "sha256": "s1", "blob": "s1.txt", "scope": "s1"},
                {"file": "r2.txt", "sha256": "s2", "blob": "s2.txt", "scope": "s1"},
            ],
        )
        pre_rep = {r["file"]: r["unit_ref"] for r in b.core.query_rows(f'SELECT file, unit_ref FROM {duckdb_ref("desk.reports")}')}
        b.core.write_files(
            "desk.reports",
            [
                {"file": "r1_new.txt", "sha256": "s1_v2", "blob": "s1_v2.txt", "scope": "s1"},
                {"file": "r2_new.txt", "sha256": "s2_v2", "blob": "s2_v2.txt", "scope": "s1"},
            ],
            rekey={"r1.txt": "r1_new.txt", "r2.txt": "r2_new.txt"},
        )
        post_rep = {r["file"]: r["unit_ref"] for r in b.core.query_rows(f'SELECT file, unit_ref FROM {duckdb_ref("desk.reports")}')}
        assert post_rep["r1_new.txt"] != post_rep["r2_new.txt"]
        assert post_rep["r1_new.txt"].rpartition(".")[0] == pre_rep["r1.txt"].rpartition(".")[0]
        assert post_rep["r2_new.txt"].rpartition(".")[0] == pre_rep["r2.txt"].rpartition(".")[0]

        b.core.write_keyed("events", [{"seq": 1, "msg": "e1"}, {"seq": 2, "msg": "e2"}], keys=["seq"])
        with b.core.catalog.read() as rev:
            pin = pin_inputs(rev, sources=["desk.awards"])
        b.core.publish_derived(
            "derived_x",
            [
                {"input_unit_ref": post_awards[1], "k": 1},
                {"input_unit_ref": post_awards[2], "k": 2},
            ],
            pin=pin,
        )
        _assert_all_live_unit_refs_distinct(b)


def test_7883_7885_expected_unit_refs_guards_stale_rekey_swap_and_delete(tmp_path: Path) -> None:
    root = tmp_path / "stale_scan_cas"
    with laceleaf.open(root, create=True) as b:
        # 1. Reused source path (#7883): scan observes a:1.0 & b:None; concurrent writer replaces a -> a:2.0.
        #    Stale move a->b MUST preserve a:2.0 untouched and report conflict on "a.txt".
        b.core.write_files(
            "_files__docs",
            [{"file": "a.txt", "sha256": "sha_old", "blob": "sha_old.txt", "scope": "s1"}],
        )
        ref_a1 = b.core.query_rows('SELECT unit_ref FROM "_files__docs"')[0]["unit_ref"]

        b.core.delete_rows("_files__docs", keys=["a.txt"])
        b.core.write_files(
            "_files__docs",
            [{"file": "a.txt", "sha256": "sha_new", "blob": "sha_new.txt", "scope": "s1"}],
        )
        ref_a2 = b.core.query_rows('SELECT unit_ref FROM "_files__docs"')[0]["unit_ref"]
        assert ref_a2 != ref_a1

        res_reused = b.core.write_files(
            "_files__docs",
            [{"file": "b.txt", "sha256": "sha_old", "blob": "sha_old.txt", "scope": "s1"}],
            rekey={"a.txt": "b.txt"},
            expected_unit_refs={"a.txt": ref_a1, "b.txt": None},
        )
        assert res_reused.conflicts == ("a.txt",)
        rows = {r["file"]: r for r in b.core.query_rows('SELECT file, sha256, unit_ref FROM "_files__docs"')}
        assert set(rows) == {"a.txt"}
        assert rows["a.txt"]["unit_ref"] == ref_a2
        assert rows["a.txt"]["sha256"] == "sha_new"

        # 2. Vanished source + free destination (#7882/#7883/#7884): drop a, then stale rekey a->b yields a fresh add.
        b.core.delete_rows("_files__docs", keys=["a.txt"])
        res_vanished = b.core.write_files(
            "_files__docs",
            [{"file": "b.txt", "sha256": "sha_old", "blob": "sha_old.txt", "scope": "s1"}],
            rekey={"a.txt": "b.txt"},
            expected_unit_refs={"a.txt": ref_a2, "b.txt": None},
        )
        assert res_vanished.conflicts == ()
        assert res_vanished.added == 1
        rows_v = {r["file"]: r for r in b.core.query_rows('SELECT file, sha256, unit_ref FROM "_files__docs"')}
        assert set(rows_v) == {"b.txt"}
        assert rows_v["b.txt"]["unit_ref"] not in (ref_a1, ref_a2)

        # 3. Occupied destination (#7885): start with x:ref_x, add y:ref_y concurrently, apply stale move x->y
        #    expecting y:None -> BOTH x and y remain completely intact and conflict is reported!
        b.core.write_files(
            "_files__docs",
            [{"file": "x.txt", "sha256": "sx", "blob": "sx.txt", "scope": "s1"}],
        )
        ref_x = {r["file"]: r["unit_ref"] for r in b.core.query_rows('SELECT file, unit_ref FROM "_files__docs"')}["x.txt"]
        b.core.write_files(
            "_files__docs",
            [{"file": "y.txt", "sha256": "sy", "blob": "sy.txt", "scope": "s1"}],
        )
        ref_y = {r["file"]: r["unit_ref"] for r in b.core.query_rows('SELECT file, unit_ref FROM "_files__docs"')}["y.txt"]

        res_dst = b.core.write_files(
            "_files__docs",
            [{"file": "y.txt", "sha256": "sx", "blob": "sx.txt", "scope": "s1"}],
            rekey={"x.txt": "y.txt"},
            expected_unit_refs={"x.txt": ref_x, "y.txt": None},
        )
        assert res_dst.conflicts == ("y.txt",)
        rows_dst = {r["file"]: r for r in b.core.query_rows('SELECT file, sha256, unit_ref FROM "_files__docs"')}
        assert rows_dst["x.txt"]["unit_ref"] == ref_x and rows_dst["x.txt"]["sha256"] == "sx"
        assert rows_dst["y.txt"]["unit_ref"] == ref_y and rows_dst["y.txt"]["sha256"] == "sy"

        # 4. Swap conflict (#7885): update x concurrently, then apply stale swap x <-> y -> NEITHER x NOR y changes!
        b.core.write_files(
            "_files__docs",
            [{"file": "x.txt", "sha256": "sx_v2", "blob": "sx_v2.txt", "scope": "s1"}],
        )
        ref_x2 = {r["file"]: r["unit_ref"] for r in b.core.query_rows('SELECT file, unit_ref FROM "_files__docs"')}["x.txt"]
        assert ref_x2 != ref_x

        res_swap = b.core.write_files(
            "_files__docs",
            [
                {"file": "y.txt", "sha256": "sx", "blob": "sx.txt", "scope": "s1"},
                {"file": "x.txt", "sha256": "sy", "blob": "sy.txt", "scope": "s1"},
            ],
            rekey={"x.txt": "y.txt", "y.txt": "x.txt"},
            expected_unit_refs={"x.txt": ref_x, "y.txt": ref_y},
        )
        assert res_swap.conflicts == ("x.txt",)
        rows_swap = {r["file"]: r for r in b.core.query_rows('SELECT file, sha256, unit_ref FROM "_files__docs"')}
        assert rows_swap["x.txt"]["unit_ref"] == ref_x2 and rows_swap["x.txt"]["sha256"] == "sx_v2"
        assert rows_swap["y.txt"]["unit_ref"] == ref_y and rows_swap["y.txt"]["sha256"] == "sy"

        # 5. Stale delete_keys AND stale delete_rows preserve ALL rows and head_revision (#7894).
        rev_before_del = b.catalog.head_revision()
        res_del_wf = b.core.write_files(
            "_files__docs",
            [],
            delete_keys=["x.txt", "y.txt"],
            expected_unit_refs={"x.txt": ref_x, "y.txt": ref_y},
            meta_extra={"scope:stale": "/should_not_commit"},
        )
        assert res_del_wf.conflicts == ("x.txt",)
        assert b.catalog.head_revision() == rev_before_del
        res_del_dr = b.core.delete_rows(
            "_files__docs", keys=["x.txt", "y.txt"], expected_unit_refs={"x.txt": ref_x, "y.txt": ref_y}
        )
        assert res_del_dr.conflicts == ("x.txt",)
        assert res_del_dr.removed == 0
        assert b.catalog.head_revision() == rev_before_del
        # Already-gone / no-target delete_rows also leaves head_revision unchanged.
        res_del_noop = b.core.delete_rows("_files__docs", keys=["never_existed.txt"])
        assert res_del_noop.removed == 0 and res_del_noop.conflicts == ()
        assert b.catalog.head_revision() == rev_before_del
        rows_after = {r["file"]: r for r in b.core.query_rows('SELECT file, unit_ref FROM "_files__docs"')}
        assert rows_after["x.txt"]["unit_ref"] == ref_x2
        assert rows_after["y.txt"]["unit_ref"] == ref_y
        with b.core.catalog.read() as rev:
            assert "scope:stale" not in rev.relations["_files__docs"].meta

        # 6. Codex #7890 probe 1: failed move with a replacement at vacated source leaves BOTH a and b untouched.
        rev_before_p1 = b.catalog.head_revision()
        b.core.write_files(
            "_files__docs",
            [{"file": "m.txt", "sha256": "sm_old", "blob": "sm_old.txt", "scope": "s1"}],
        )
        ref_m = {r["file"]: r["unit_ref"] for r in b.core.query_rows('SELECT file, unit_ref FROM "_files__docs"')}["m.txt"]
        b.core.write_files(
            "_files__docs",
            [{"file": "n.txt", "sha256": "sn_conc", "blob": "sn_conc.txt", "scope": "s1"}],
        )
        before_p1 = {
            r["file"]: (r["sha256"], r["unit_ref"])
            for r in b.core.query_rows('SELECT file, sha256, unit_ref FROM "_files__docs"')
        }
        rev_p1 = b.catalog.head_revision()
        res_p1 = b.core.write_files(
            "_files__docs",
            [
                {"file": "n.txt", "sha256": "sm_old", "blob": "sm_old.txt", "scope": "s1"},
                {"file": "m.txt", "sha256": "sm_new", "blob": "sm_new.txt", "scope": "s1"},
            ],
            rekey={"m.txt": "n.txt"},
            expected_unit_refs={"m.txt": ref_m, "n.txt": None},
            meta_extra={"scope:p1": "/nope"},
        )
        assert res_p1.conflicts == ("n.txt",)
        assert b.catalog.head_revision() == rev_p1
        assert {
            r["file"]: (r["sha256"], r["unit_ref"])
            for r in b.core.query_rows('SELECT file, sha256, unit_ref FROM "_files__docs"')
        } == before_p1
        with b.core.catalog.read() as rev:
            assert "scope:p1" not in rev.relations["_files__docs"].meta
        assert rev_p1 > rev_before_p1

        # 7. Codex #7890 probe 2: guarded mode="replace" with stale expected_unit_ref leaves relation untouched.
        b.core.write_files(
            "_files__docs",
            [{"file": "m.txt", "sha256": "sm_conc", "blob": "sm_conc.txt", "scope": "s1"}],
        )
        before_p2 = {
            r["file"]: (r["sha256"], r["unit_ref"])
            for r in b.core.query_rows('SELECT file, sha256, unit_ref FROM "_files__docs"')
        }
        rev_p2 = b.catalog.head_revision()
        res_p2 = b.core.write_files(
            "_files__docs",
            [{"file": "m.txt", "sha256": "sm_stale", "blob": "sm_stale.txt", "scope": "s1"}],
            mode="replace",
            expected_unit_refs={"m.txt": ref_m},
        )
        assert res_p2.conflicts == ("m.txt",)
        assert b.catalog.head_revision() == rev_p2
        assert {
            r["file"]: (r["sha256"], r["unit_ref"])
            for r in b.core.query_rows('SELECT file, sha256, unit_ref FROM "_files__docs"')
        } == before_p2
        _assert_all_live_unit_refs_distinct(b)


def test_7901_expected_descriptor_guards_first_reg_scope_retag_and_delete(tmp_path: Path) -> None:
    root = tmp_path / "desc_cas"
    with laceleaf.open(root, create=True) as b:
        # 1. Competing first registration: both scan None; first succeeds, second sees conflict with zero mutations.
        res1 = b.core.write_files(
            "_files__docs",
            [{"file": "in/a.txt", "sha256": "sa", "blob": "sa.txt", "scope": "in"}],
            expected_descriptor=None,
            meta_extra={"scope:in": "/dir_a"},
        )
        assert res1.conflicts == () and res1.added == 1
        rev1 = b.catalog.head_revision()

        res2 = b.core.write_files(
            "_files__docs",
            [{"file": "in/b.txt", "sha256": "sb", "blob": "sb.txt", "scope": "in"}],
            expected_descriptor=None,
            meta_extra={"scope:in": "/dir_b"},
        )
        assert res2.conflicts == ("_files__docs",)
        assert b.catalog.head_revision() == rev1
        assert [r["file"] for r in b.core.query_rows('SELECT file FROM "_files__docs"')] == ["in/a.txt"]

        # 2. Same-unit_ref scope adoption (#7901): parent scans desc1; child retags scope (same unit_ref);
        #    stale parent delete_keys with expected_descriptor=desc1 conflicts and preserves child's live row.
        with b.core.catalog.read() as rev:
            desc1 = rev.relations["_files__docs"]
        ref_a = b.core.query_rows('SELECT unit_ref FROM "_files__docs"')[0]["unit_ref"]

        b.core.write_files(
            "_files__docs",
            [{"file": "in/a.txt", "sha256": "sa", "blob": "sa.txt", "scope": "in/sub"}],
            expected_descriptor=desc1,
            meta_extra={"scope:in/sub": "/dir_a/sub"},
        )
        assert b.core.query_rows('SELECT unit_ref, scope FROM "_files__docs"') == [
            {"unit_ref": ref_a, "scope": "in/sub"}
        ]
        rev2 = b.catalog.head_revision()

        stale_parent = b.core.write_files(
            "_files__docs",
            [],
            delete_keys=["in/a.txt"],
            expected_descriptor=desc1,
        )
        assert stale_parent.conflicts == ("_files__docs",)
        assert b.catalog.head_revision() == rev2
        assert b.core.query_rows('SELECT file, scope FROM "_files__docs"') == [{"file": "in/a.txt", "scope": "in/sub"}]

        # 3. delete_rows also checks expected_descriptor and rolls back without advancing head_revision.
        stale_del = b.core.delete_rows("_files__docs", keys=["in/a.txt"], expected_descriptor=desc1)
        assert stale_del.conflicts == ("_files__docs",)
        assert b.catalog.head_revision() == rev2

        with b.core.catalog.read() as rev:
            desc2 = rev.relations["_files__docs"]
        ok_del = b.core.delete_rows("_files__docs", keys=["in/a.txt"], expected_descriptor=desc2)
        assert ok_del.conflicts == () and ok_del.removed == 1
        assert b.catalog.head_revision() == rev2 + 1

        # 4. Dropped or replaced relation returns conflict (not unknown_name / policy_violation) with zero rev bump (#7905).
        b.core.drop("_files__docs")
        rev3 = b.catalog.head_revision()
        del_after_drop = b.core.delete_rows("_files__docs", keys=["in/a.txt"], expected_descriptor=desc2)
        assert del_after_drop.conflicts == ("_files__docs",)
        assert b.catalog.head_revision() == rev3

        b.core.write_keyed("_files__docs", [{"id": 1}], keys=["id"])
        rev4 = b.catalog.head_revision()
        wf_replaced = b.core.write_files(
            "_files__docs",
            [{"file": "in/c.txt", "sha256": "sc", "blob": "sc.txt", "scope": "in"}],
            expected_descriptor=desc2,
        )
        assert wf_replaced.conflicts == ("_files__docs",)
        del_replaced = b.core.delete_rows("_files__docs", keys=["in/a.txt"], expected_descriptor=desc2)
        assert del_replaced.conflicts == ("_files__docs",)
        assert b.catalog.head_revision() == rev4

        with pytest.raises(TypeError):
            b.core.write_keyed("other_k", [{"id": 1}], keys=["id"], expected_descriptor=None)  # type: ignore[call-arg]


def test_reclaim_tombstoned_files_blobs_and_page_cache(tmp_path: Path) -> None:
    """Core.reclaim() / b.gc() reclaims tombstoned blobs and cached page PNGs without deleting live delta parts."""
    root = tmp_path / "reclaim_tombstones"
    gone_pdf = make_pdf(tmp_path / "gone.pdf", ["Gone page one", "Gone page two"])
    keep_pdf = make_pdf(tmp_path / "keep.pdf", ["Keep page one"])

    with laceleaf.open(root, create=True) as b:
        b.add_files("docs", {"gone.pdf": gone_pdf, "keep.pdf": keep_pdf})
        rows_before = {r["file"]: r for r in b["docs"].rows()}
        gone_blob = root / "blobs" / rows_before["gone.pdf"]["blob"]
        keep_blob = root / "blobs" / rows_before["keep.pdf"]["blob"]
        assert gone_blob.is_file() and keep_blob.is_file()

        gone_pngs = [b.render_page(rows_before["gone.pdf"]["unit_ref"], dpi=50, page=p) for p in (1, 2)]
        keep_png = b.render_page(rows_before["keep.pdf"]["unit_ref"], dpi=50, page=1)
        assert all(p.is_file() for p in gone_pngs) and keep_png.is_file()

        # (a) drop_files appends a tombstone delta part without compacting; gc() must reclaim gone.pdf's blob + PNGs
        #     while keeping both base+delta Parquet parts and keep.pdf's blob + PNG intact.
        b.drop_files("docs", ["gone.pdf"])
        with b.core.catalog.read() as rev:
            parts_before_gc = rev.relations["_files__docs"].parts
        assert len(parts_before_gc) == 2

        summary = b.gc()
        assert summary.blobs == 1
        assert summary.pages == 2
        assert not gone_blob.exists()
        assert not any(p.exists() for p in gone_pngs)
        assert keep_blob.is_file()
        assert keep_png.is_file()

        # (e) Base + delta Parquet parts remain on disk and reading keep.pdf works cleanly.
        for part in parts_before_gc:
            assert (root / "data" / part).is_file()
        remaining = b["docs"].rows()
        assert [r["file"] for r in remaining] == ["keep.pdf"]
        assert b.file_path("docs", "keep.pdf") == keep_blob
        assert b.render_page(rows_before["keep.pdf"]["unit_ref"], dpi=50, page=1) == keep_png


def test_reclaim_tombstones_respects_snapshots_shared_collections_overwrites_and_pins(tmp_path: Path) -> None:
    """Tombstone GC keeps blobs/PNGs referenced by snapshots, other collections, or active pins, and reclaims replaced versions."""
    root = tmp_path / "reclaim_edges"
    pdf_a = make_pdf(tmp_path / "a.pdf", ["Alpha v1", "Alpha page 2"])
    pdf_b = make_pdf(tmp_path / "b.pdf", ["Beta keep"])
    pdf_shared = make_pdf(tmp_path / "shared.pdf", ["Shared across collections"])
    pdf_v2 = make_pdf(tmp_path / "a_v2.pdf", ["Alpha v2 updated"])

    with laceleaf.open(root, create=True) as b:
        # (b) Snapshot still contains gone.pdf -> gc() must keep its blob + cached page PNGs until snapshot is dropped.
        b.add_files("docs", {"gone.pdf": pdf_a, "keep.pdf": pdf_b})
        doc_rows = {r["file"]: r for r in b["docs"].rows()}
        gone_blob = root / "blobs" / doc_rows["gone.pdf"]["blob"]
        keep_blob = root / "blobs" / doc_rows["keep.pdf"]["blob"]
        gone_pngs = [b.render_page(doc_rows["gone.pdf"]["unit_ref"], dpi=50, page=p) for p in (1, 2)]
        keep_png = b.render_page(doc_rows["keep.pdf"]["unit_ref"], dpi=50, page=1)

        b.snapshot("has_gone")
        b.drop_files("docs", ["gone.pdf"])

        gc_snap = b.gc()
        assert gc_snap.blobs == 0 and gc_snap.pages == 0
        assert gone_blob.is_file() and all(p.is_file() for p in gone_pngs)
        with laceleaf.open(root, snapshot="has_gone") as snap:
            assert sorted(r["file"] for r in snap["docs"].rows()) == ["gone.pdf", "keep.pdf"]
            assert snap.file_path("docs", "gone.pdf").is_file()

        # Dropping the snapshot makes gone.pdf's blob + page PNGs reclaimable.
        b.drop_snapshot("has_gone")
        gc_after_snap = b.gc()
        assert gc_after_snap.blobs == 1 and gc_after_snap.pages == 2
        assert not gone_blob.exists() and not any(p.exists() for p in gone_pngs)
        assert keep_blob.is_file() and keep_png.is_file()

        # (c) Two collections sharing the same sha256/blob: dropping from only one keeps blob + cached PNGs.
        b.add_files("col1", {"s.pdf": pdf_shared, "other.pdf": pdf_b})
        b.add_files("col2", {"copy.pdf": pdf_shared})
        col1_rows = {r["file"]: r for r in b["col1"].rows()}
        shared_blob = root / "blobs" / col1_rows["s.pdf"]["blob"]
        shared_png = b.render_page(col1_rows["s.pdf"]["unit_ref"], dpi=50, page=1)

        b.drop_files("col1", ["s.pdf"])
        gc_shared = b.gc()
        assert gc_shared.blobs == 0 and gc_shared.pages == 0
        assert shared_blob.is_file() and shared_png.is_file()
        assert b.file_path("col2", "copy.pdf") == shared_blob

        # Once the second collection also drops it, gc() reclaims blob + cached PNG.
        b.drop_files("col2", ["copy.pdf"])
        gc_shared_gone = b.gc()
        assert gc_shared_gone.blobs == 1 and gc_shared_gone.pages == 1
        assert not shared_blob.exists() and not shared_png.exists()

        # (d) In-place overwrite via sync_folder + drop-and-readd: old blob/PNG reclaimed, live one kept.
        folder = tmp_path / "sync_dir"
        folder.mkdir()
        shutil.copyfile(pdf_a, folder / "report.pdf")
        b.sync_folder("synced", folder)
        v1_row = b["synced"].rows()[0]
        v1_blob = root / "blobs" / v1_row["blob"]
        v1_png = b.render_page(v1_row["unit_ref"], dpi=50, page=1)

        shutil.copyfile(pdf_v2, folder / "report.pdf")
        b.sync_folder("synced", folder)
        v2_row = b["synced"].rows()[0]
        v2_blob = root / "blobs" / v2_row["blob"]
        v2_png = b.render_page(v2_row["unit_ref"], dpi=50, page=1)
        assert v1_blob != v2_blob

        gc_upd = b.gc()
        assert gc_upd.blobs == 1 and gc_upd.pages == 1
        assert not v1_blob.exists() and not v1_png.exists()
        assert v2_blob.is_file() and v2_png.is_file()

        # Drop and re-sync with the same bytes keeps the live blob + cached PNG.
        b.drop_files("synced", ["report.pdf"])
        b.sync_folder("synced", folder)
        gc_readd = b.gc()
        assert gc_readd.blobs == 0 and gc_readd.pages == 0
        assert v2_blob.is_file() and v2_png.is_file()

        # Active reader pinned before drop_files keeps the pre-drop blob + PNG alive until pin exits.
        with b.core.catalog.read():
            b.drop_files("synced", ["report.pdf"])
            gc_pinned = b.gc()
            assert gc_pinned.blobs == 0 and gc_pinned.pages == 0
            assert v2_blob.is_file() and v2_png.is_file()
        gc_unpinned = b.gc()
        assert gc_unpinned.blobs == 1 and gc_unpinned.pages == 1
        assert not v2_blob.exists() and not v2_png.exists()

