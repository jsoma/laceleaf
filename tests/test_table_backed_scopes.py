"""Regression tests for table-backed `_scopes__<layer>` storage and O(1) catalog metadata/SQL."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import duckdb
import pyarrow as pa
import pytest

import laceleaf
from laceleaf.pipeline import calls as run_core
from laceleaf.pipeline import scopes


def _json_size(obj: Any) -> int:
    return len(json.dumps(obj, default=lambda v: dict(v) if hasattr(v, "items") else str(v)))


def test_table_backed_scopes_keep_catalog_meta_and_status_sql_constant_size_at_2000_rows(tmp_path: Path) -> None:
    """2,000-row recipe refresh stores membership in `_scopes__<layer>`, keeping `_laceleaf_recipes.meta`,
    `<layer>.meta`, and `p1.out_status` SQL O(1) with zero inline `IN (...)` or `VALUES (...)` lists."""
    n = 2000
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("items", pa.table({"id": list(range(1, n + 1)), "v": [f"v{i}" for i in range(1, n + 1)]}), key="id")

        @laceleaf.tool(columns={"out_v": str}, version=1)
        def tag(row: laceleaf.Row) -> dict[str, Any]:
            return {"out_v": str(row["v"])}

        p1 = b.project("p1")
        p1.define("out", tag, over="items")
        p1.refresh()

        with b.core.catalog.read() as rev:
            recipes_desc = rev.relations["_laceleaf_recipes"]
            made = recipes_desc.meta["published"]["p1"]["out"]
            layer_desc = rev.relations[made]
            scopes_name = scopes.scopes_backing_name(made)
            status_desc = rev.relations["p1.out_status"]

            assert scopes_name in rev.relations
            scopes_desc = rev.relations[scopes_name]
            assert scopes_desc.policy == "keyed"
            assert scopes_desc.keys == ("scope_kind", "owner", "entity")
            assert scopes_desc.meta["internal"] is True
            assert scopes_desc.meta["scopes_for"] == made
            assert scopes_name not in b.names()

            # Clean cut: no per-unit entity lists in catalog JSON metadata.
            for owner_rec in layer_desc.meta["scopes"].values():
                assert "units" not in owner_rec
            assert recipes_desc.meta["scopes"]["p1"]["out"] == {"layer": made}

            # O(1) metadata and status view SQL sizes (well under 4 KB even for 2,000 rows).
            assert _json_size(dict(recipes_desc.meta)) < 4096
            assert _json_size(dict(layer_desc.meta)) < 4096
            status_sql = str(status_desc.meta["sql"])
            assert len(status_sql) < 4096
            assert scopes_name in status_sql
            assert scopes_name in status_desc.dependencies
            assert "items:1'" not in status_sql

            parts_after_first = scopes_desc.parts
            rev_after_first = rev.revision

        # Exact row counts in `_scopes__<made>` for both layer and stage scopes.
        counts = dict(
            b.core.query_rows(
                f'SELECT scope_kind, count(*) AS n FROM main."{scopes_name}" GROUP BY scope_kind ORDER BY scope_kind'
            )[i].values()
            for i in range(2)
        )
        assert counts == {"layer": n, "stage": n}

        # Unchanged refresh is a cheap no-op: no new `_scopes__` parts and no catalog revision bump.
        p1.refresh()
        with b.core.catalog.read() as rev:
            assert rev.relations[scopes_name].parts == parts_after_first
            assert rev.revision == rev_after_first

        # Targeted bind of `p1.out_status` automatically binds `_scopes__<made>` and returns all 2,000 done rows.
        with b.core._read_rev() as rev, b.core._read_cursor(rev, targets=["p1.out_status"]) as con:
            row = con.execute('SELECT count(*) FROM p1."out_status" WHERE state = \'done\'').fetchone()
            assert row == (n,)


def test_scopes_written_once_per_multi_flush_run_and_ownership_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Streaming mid-run flushes write `_scopes__<into>` once, and unowned `_scopes__<into>` is refused."""
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("items", pa.table({"id": list(range(1, 25))}), key="id")
        b.save_view("picked", "SELECT * FROM items")

        @laceleaf.tool(columns={"v": int}, version=1)
        def dbl(row: laceleaf.Row) -> dict[str, Any]:
            return {"v": int(row["id"]) * 2}

        real_run = run_core.run

        def small_flush_run(*args: Any, **kwargs: Any) -> Any:
            kwargs["flush_units"] = 4
            return real_run(*args, **kwargs)

        monkeypatch.setattr(run_core, "run", small_flush_run)
        b.run(dbl, over="picked", into="doubled")

        with b.core.catalog.read() as rev:
            # 24 rows with flush_units=4 -> 6 flushes for results/status, but only 1 part for `_scopes__doubled`.
            assert len(rev.relations["doubled"].parts) == 6
            assert len(rev.relations["_scopes__doubled"].parts) == 1
            assert "units" not in next(iter(rev.relations["doubled"].meta["scopes"].values()))

        # Unowned `_scopes__other` collides before any tool call runs.
        b.core.write_keyed("_scopes__other", [{"id": 1}], keys=["id"])
        called: list[int] = []

        @laceleaf.tool(columns={"v": int}, version=1)
        def spy(row: laceleaf.Row) -> dict[str, Any]:
            called.append(int(row["id"]))
            return {"v": int(row["id"])}

        with pytest.raises(laceleaf.LaceleafError) as exc:
            b.run(spy, over="picked", into="other")
        assert exc.value.code == "name_collision"
        assert called == []


def test_adhoc_adoption_core_drop_and_snapshot_restore(tmp_path: Path) -> None:
    """Adhoc adoption seeds `_scopes__<layer>`, additive adhoc runs keep prior entities, and drop/restore stays atomic."""
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("items", [{"id": 1, "t": "a"}, {"id": 2, "t": "b"}, {"id": 3, "t": "c"}], key="id")
        b.save_view("v_one", "SELECT * FROM items WHERE id = 1")

        @laceleaf.tool(columns={"u": str}, version=1)
        def up(row: laceleaf.Row) -> dict[str, Any]:
            return {"u": str(row["t"]).upper()}

        b.run(up, over="SELECT * FROM items WHERE id IN (1, 2)", into="adopted")
        with b.core.catalog.read() as rev:
            assert "_scopes__adopted" not in rev.relations
        b.run(up, over="v_one", into="adopted")
        with b.core.catalog.read() as rev:
            assert set(rev.relations["adopted"].meta["scopes"]) >= {"adhoc"}
            assert "_scopes__adopted" in rev.relations
        adhoc_rows = b.core.query_rows(
            "SELECT entity FROM main.\"_scopes__adopted\" WHERE scope_kind = 'layer' AND owner = 'adhoc' ORDER BY entity"
        )
        assert [r["entity"] for r in adhoc_rows] == ["items:1", "items:2"]

        b.run(up, over="SELECT * FROM items WHERE id = 3", into="adopted")
        adhoc_rows2 = b.core.query_rows(
            "SELECT entity FROM main.\"_scopes__adopted\" WHERE scope_kind = 'layer' AND owner = 'adhoc' ORDER BY entity"
        )
        assert [r["entity"] for r in adhoc_rows2] == ["items:1", "items:2", "items:3"]
        with b.core.catalog.read() as rev:
            adopted_status_sql = str(rev.relations["adopted_status"].meta["sql"])
            assert "_scopes__adopted" in adopted_status_sql
            assert "VALUES (" not in adopted_status_sql
        assert len(b.sql("SELECT unit_ref FROM adopted_status WHERE state = 'done'").fetchall()) == 3

        b.snapshot("before_drop")
        b.drop("adopted")
        with b.core.catalog.read() as rev:
            assert "adopted" not in rev.relations
            assert "_scopes__adopted" not in rev.relations
        b.restore("before_drop")
        with b.core.catalog.read() as rev:
            assert "_scopes__adopted" in rev.relations
        assert len(b.sql("SELECT unit_ref FROM adopted_status WHERE state = 'done'").fetchall()) == 3


def test_shared_recipe_drop_tombstones_stage_scope_and_publish_pull_hides_scopes_table(tmp_path: Path) -> None:
    """Shared `recipes.drop` tombstones dropped stage scope, publish hides `_scopes__` from `read.duckdb`, and pull works."""
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("items", [{"id": 1, "t": "a"}, {"id": 2, "t": "b"}, {"id": 3, "t": "c"}], key="id")

        @laceleaf.tool(columns={"u": str}, version=1)
        def up(row: laceleaf.Row) -> dict[str, Any]:
            return {"u": str(row["t"]).upper()}

        p1 = b.project("p1")
        p2 = b.project("p2")
        p1.define("out", up, over="items")
        p2.define("out", up, over="items")
        p1.refresh()
        p2.refresh()
        with b.core.catalog.read() as rev:
            made = rev.relations["_laceleaf_recipes"].meta["published"]["p1"]["out"]
            assert rev.relations["_laceleaf_recipes"].meta["published"]["p2"]["out"] == made
            scopes_name = scopes.scopes_backing_name(made)
        stage_owners = {
            r["owner"]
            for r in b.core.query_rows(f'SELECT DISTINCT owner FROM main."{scopes_name}" WHERE scope_kind = \'stage\'')
        }
        assert stage_owners == {"p1:out", "p2:out"}

        b.drop("p1.out")
        with b.core.catalog.read() as rev:
            assert made in rev.relations
            assert scopes_name in rev.relations
        stage_owners_after = {
            r["owner"]
            for r in b.core.query_rows(f'SELECT DISTINCT owner FROM main."{scopes_name}" WHERE scope_kind = \'stage\'')
        }
        assert stage_owners_after == {"p2:out"}

        remote_dir = tmp_path / "remote"
        remote_url = remote_dir.as_uri()
        pub = b.publish(remote_url)
        manifest = json.loads((remote_dir / "manifests" / f"{pub['edition']}.json").read_text(encoding="utf-8"))
        assert all(not rel.startswith("_scopes__") for rel in manifest["read"]["relations"])
        read_db_path = remote_dir / "files" / manifest["read"]["file"]
        with duckdb.connect(str(read_db_path), read_only=True) as rcon:
            tbls = {
                r[0]
                for r in rcon.execute(
                    "SELECT table_name FROM information_schema.tables WHERE table_schema = 'main'"
                ).fetchall()
            }
            assert all(not t.startswith("_scopes__") for t in tbls)

        with laceleaf.open(remote_url) as pulled:
            assert all(not n.startswith("_scopes__") for n in pulled.names())
            assert len(pulled.sql("SELECT unit_ref FROM p2.out_status WHERE state = 'done'").fetchall()) == 3

        b.drop("p2.out")
        with b.core.catalog.read() as rev:
            assert made not in rev.relations
            assert scopes_name not in rev.relations


def test_strict_failure_preserves_scope_tombstones_until_retry_commits_removals(tmp_path: Path) -> None:
    """A `strict=True` mid-run failure must not tombstone removed entities in `_scopes__<layer>` before
    `valid_removed` commits, so the subsequent retry still sees and removes them cleanly."""
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("items", [{"id": 1, "t": "a"}, {"id": 2, "t": "b"}, {"id": 3, "t": "c"}], key="id")
        b.save_view("picked", "SELECT * FROM items WHERE id IN (1, 2)")

        fail_three = True

        @laceleaf.tool(columns={"u": str}, version=1)
        def up(row: laceleaf.Row) -> dict[str, Any]:
            if fail_three and int(row["id"]) == 3:
                raise RuntimeError("boom on 3")
            return {"u": str(row["t"]).upper()}

        b.run(up, over="picked", into="out", strict=True)
        assert sorted(r[0] for r in b.sql("SELECT u FROM out").fetchall()) == ["A", "B"]

        # Switch view from [1, 2] -> [1, 3]: items:3 fails under strict=True; items:2 must NOT be orphaned.
        b.save_view("picked", "SELECT * FROM items WHERE id IN (1, 3)")
        with pytest.raises(laceleaf.LaceleafError):
            b.run(up, over="picked", into="out", strict=True)

        # items:2 is still held in `_scopes__out` and still live in `out` because valid_removed did not commit.
        held_after_fail = sorted(
            r["entity"]
            for r in b.core.query_rows('SELECT entity FROM main."_scopes__out" WHERE scope_kind = \'layer\'')
        )
        assert "items:2" in held_after_fail
        assert sorted(r[0] for r in b.sql("SELECT u FROM out").fetchall()) == ["A", "B"]

        # Retry succeeds: items:3 is written and items:2 is removed from both `out` and `_scopes__out`.
        fail_three = False
        plan_retry = b.plan(up, over="picked", into="out")
        assert plan_retry.to_run == 1 and plan_retry.to_remove == 1
        res = b.run(up, over="picked", into="out", strict=True)
        assert res.summary.removed == 1
        assert sorted(r[0] for r in b.sql("SELECT u FROM out").fetchall()) == ["A", "C"]
        held_after_retry = sorted(
            r["entity"]
            for r in b.core.query_rows('SELECT entity FROM main."_scopes__out" WHERE scope_kind = \'layer\'')
        )
        assert held_after_retry == ["items:1", "items:3"]


def test_scopes_backing_compacts_above_max_parts_and_preserves_removed_sql(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exceeding `MAX_PARTS` compacts `_scopes__<layer>` into 1 clean part with exact membership and removals."""
    monkeypatch.setattr(scopes, "MAX_PARTS", 3)
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("items", [{"id": i, "t": f"t{i}"} for i in range(1, 10)], key="id")

        @laceleaf.tool(columns={"u": str}, version=1)
        def up(row: laceleaf.Row) -> dict[str, Any]:
            return {"u": str(row["t"]).upper()}

        # 5 distinct scope mutations exceed MAX_PARTS=3 and trigger `_compact_keyed_parts`.
        for window in ("id IN (1, 2, 3)", "id IN (2, 3, 4)", "id IN (3, 4, 5)", "id IN (4, 5, 6)", "id IN (5, 6, 7)"):
            b.save_view("win", f"SELECT * FROM items WHERE {window}")
            b.run(up, over="win", into="out", strict=True)

        with b.core.catalog.read() as rev:
            assert len(rev.relations["_scopes__out"].parts) <= 3

        held = sorted(
            r["entity"]
            for r in b.core.query_rows('SELECT entity FROM main."_scopes__out" WHERE scope_kind = \'layer\'')
        )
        assert held == ["items:5", "items:6", "items:7"]
        assert sorted(r[0] for r in b.sql("SELECT u FROM out").fetchall()) == ["T5", "T6", "T7"]

        # Subsequent narrowing still accurately detects removals against the compacted part.
        b.save_view("win", "SELECT * FROM items WHERE id = 6")
        p = b.plan(up, over="win", into="out")
        assert p.to_remove == 2 and p.reused == 1 and p.to_run == 0
        res = b.run(up, over="win", into="out", strict=True)
        assert res.summary.removed == 2
        assert sorted(r[0] for r in b.sql("SELECT u FROM out").fetchall()) == ["T6"]
