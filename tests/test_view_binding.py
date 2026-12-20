"""Which views a connection binds: only what a read needs, and after a write only what changed."""
from __future__ import annotations

import shutil
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any

import duckdb
import pr3_fakes as fakes
import pyarrow.parquet as pq
import pytest
from conftest import make_pdf

import laceleaf
from laceleaf import LaceleafError
from laceleaf.citations import sql as citations_sql
from laceleaf.core import bind as core_bind
from laceleaf.core import pool as core_pool
from laceleaf.core.engine import pin_inputs
from laceleaf.sources import attach


@laceleaf.tool(columns={"tag": str}, version=1)
def _tag_row(row: Any) -> dict[str, str]:
    return {"tag": f"tagged:{row['text']}"}


@laceleaf.tool(columns={"ocr_text": str}, version=1)
def _ocr_file(file: laceleaf.File) -> dict[str, str]:
    return {"ocr_text": f"{file.text().strip()}@ocr"}


@laceleaf.tool(columns={"feed_val": str}, version=1)
def _feed_file(file: laceleaf.File) -> dict[str, str]:
    (ocr_rows,) = file.using.values()
    return {"feed_val": f"{ocr_rows[0]['ocr_text']}|feed"}


def _drain_pool(b: laceleaf.Bucket) -> None:
    b._release_cached_handles(drop_warm_conn=True)
    core_pool._drain_idle_binds(b.core._idle_binds, b.core._read_lock, b.core._idle_epoch)


def _install_bind_spies(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[list[str], list[int]]:
    bound_views: list[str] = []
    cite_binds = [0]
    orig_bind_rel = core_bind._bind_relation_view
    orig_bind_cites = citations_sql.bind_citation_views

    def _spy_bind_rel(core: Any, con: Any, rev: Any, name: str, *args: Any, **kwargs: Any) -> bool:
        bound_views.append(name)
        return orig_bind_rel(core, con, rev, name, *args, **kwargs)

    def _spy_bind_cites(*args: Any, **kwargs: Any) -> Any:
        cite_binds[0] += 1
        return orig_bind_cites(*args, **kwargs)

    monkeypatch.setattr(core_bind, "_bind_relation_view", _spy_bind_rel)
    monkeypatch.setattr(citations_sql, "bind_citation_views", _spy_bind_cites)
    return bound_views, cite_binds


def test_incremental_sync_propagates_schema_evolution_row_updates_view_edits_deletes_and_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Incremental view sync handles widening, narrowing, row updates, view replacement/deletion, and `*_status`."""
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("items", [{"id": 1, "text": "alpha"}, {"id": 2, "text": "beta"}], key="id")
        b.save_view("v_pass", "SELECT * FROM items")
        b.save_view("v_down", "SELECT * FROM v_pass")
        b.define("tagged", _tag_row, over="items")
        b.refresh()

        # Prime an unmaterialized pooled read connection on the full graph.
        _drain_pool(b)
        with b.core._read_rev() as rev0, b.core._read_cursor(rev0) as con:
            assert con.execute("SELECT DISTINCT state FROM tagged_status").fetchall() == [("done",)]
        assert b.core._idle_binds
        warm = b.core._idle_binds[-1]

        cold_binds = 0
        orig_bind = core_bind.bind_connection

        def _count_bind(*args: Any, **kwargs: Any) -> Any:
            nonlocal cold_binds
            cold_binds += 1
            return orig_bind(*args, **kwargs)

        monkeypatch.setattr(core_bind, "bind_connection", _count_bind)

        # 1. Row update + view schema widening (add `extra` column on v_pass) propagates to v_down & `tagged_status`.
        b.core.write_keyed(
            "items",
            [{"id": 1, "text": "alpha_v2"}, {"id": 2, "text": "beta"}],
            keys=["id"],
        )
        b.core.save_view("v_pass", "SELECT unit_ref, id, text, id * 10 AS extra FROM items")
        with b.core._read_rev() as rev1, b.core._read_cursor(rev1, targets=["v_down", "tagged_status"]) as con:
            cols = [c for c, *_ in con.execute("DESCRIBE SELECT * FROM v_down").fetchall()]
            assert "extra" in cols
            assert sorted(con.execute("SELECT id, text, extra FROM v_down").fetchall()) == [
                (1, "alpha_v2", 10),
                (2, "beta", 20),
            ]
            states = dict(
                con.execute(
                    "SELECT i.id, s.state FROM items i JOIN tagged_status s ON s.unit_ref = i.unit_ref"
                ).fetchall()
            )
            assert states == {1: "out_of_date", 2: "done"}
        assert b.core._idle_binds[-1] is warm
        assert cold_binds == 0

        # 2. View replacement (narrowing v_pass to drop `extra`) propagates cleanly to v_down.
        b.core.save_view("v_pass", "SELECT unit_ref, id, text FROM items")
        with b.core._read_rev() as rev2, b.core._read_cursor(rev2, targets=["v_down"]) as con:
            cols = [c for c, *_ in con.execute("DESCRIBE SELECT * FROM v_down").fetchall()]
            assert "extra" not in cols
            assert sorted(con.execute("SELECT id, text FROM v_down").fetchall()) == [
                (1, "alpha_v2"),
                (2, "beta"),
            ]
        assert b.core._idle_binds[-1] is warm
        assert cold_binds == 0

        # 3. View deletion drops removed views from the warm connection cleanly.
        b.core.drop("v_down")
        b.core.drop("v_pass")
        with b.core._read_rev() as rev3, b.core._read_cursor(rev3, targets=["items"]) as con:
            assert con.execute("SELECT count(*) FROM items").fetchone() == (2,)
            with pytest.raises(duckdb.Error):
                con.execute("SELECT * FROM v_down")
        assert "v_down" not in warm.state.bound_names and "v_pass" not in warm.state.bound_names
        assert cold_binds == 0

        # 4. Citation read helpers (`cite`, `read`, `stream_citations`) reuse the warm connection.
        item1_ref = b.core.query_rows("SELECT unit_ref FROM items WHERE id = 1")[0]["unit_ref"]
        c = b.core.cite(item1_ref, "alpha_v2", field="text")
        b.core.write_keyed("notes", [{"id": 1, "cite": c}], keys=["id"], cite_columns=["cite"])
        assert b.core.read(c.ref).quote == "alpha_v2"
        streamed = b.core.citations("notes")
        assert len(streamed) == 1 and streamed[0].quote == "alpha_v2"
        assert cold_binds == 0


def test_data_only_updates_skip_downstream_view_rebinds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Data-only parts updates rebind only the changed leaf relation; out-of-closure views still drop cleanly."""
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("items", [{"id": 1, "v": "v1"}], key="id")
        b.add_table("other", [{"id": 10}], key="id")
        b.save_view("v_mid", "SELECT unit_ref, id, v FROM items")
        b.save_view("v_top", "SELECT id, v || '!' AS out FROM v_mid")
        b._release_cached_handles(drop_warm_conn=True)

        with b.core._read_rev() as rev, b.core._read_cursor(rev) as con:
            assert con.execute("SELECT id, out FROM v_top").fetchall() == [(1, "v1!")]
        assert b.core._idle_binds
        warm = b.core._idle_binds[-1]

        bound_views: list[str] = []
        orig_bind = core_bind._bind_relation_view

        def _spy_bind(core: Any, con: Any, rev: Any, name: str, *args: Any, **kwargs: Any) -> bool:
            bound_views.append(name)
            return orig_bind(core, con, rev, name, *args, **kwargs)

        monkeypatch.setattr(core_bind, "_bind_relation_view", _spy_bind)

        # Full sync after data-only write: only `items` is rebound; v_mid and v_top stay bound.
        b.core.write_keyed("items", [{"id": 1, "v": "v2"}, {"id": 2, "v": "v3"}], keys=["id"])
        bound_views.clear()
        with b.core._read_rev() as rev, b.core._read_cursor(rev) as con:
            assert sorted(con.execute("SELECT id, out FROM v_top").fetchall()) == [(1, "v2!"), (2, "v3!")]
        assert "items" in bound_views
        assert "v_mid" not in bound_views and "v_top" not in bound_views

        # Scoped sync for `other` after data-only write on `items` drops out-of-closure `v_top`.
        b.core.write_keyed("items", [{"id": 1, "v": "v4"}], keys=["id"])
        bound_views.clear()
        with b.core._read_rev() as rev, b.core._read_cursor(rev, targets=["other"]) as con:
            assert con.execute("SELECT id FROM other").fetchall() == [(10,)]
        assert "v_top" not in warm.state.bound_names and "items" not in warm.state.bound_names
        assert "v_top" not in bound_views

        with b.core._read_rev() as rev, b.core._read_cursor(rev, targets=["v_top"]) as con:
            assert sorted(con.execute("SELECT id, out FROM v_top").fetchall()) == [(1, "v4!"), (2, "v3!")]


def test_repointing_recipe_in_laceleaf_recipes_invalidates_bound_status_view(tmp_path: Path) -> None:
    """Modifying `_laceleaf_recipes` (unpublishing/repointing a stage) invalidates bound `*_status` views."""
    @laceleaf.tool(columns={"val": str}, version=1)
    def _stage_ref_tool(row: Any) -> dict[str, str]:
        return {"val": f"s:{row['text']}"}

    @laceleaf.tool(columns={"out": str}, version=1)
    def _consumer_tool(row: Any) -> dict[str, str]:
        return {"out": f"c:{row['text']}"}

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("items", [{"id": 1, "text": "alpha"}], key="id")
        b.define("profiles", _stage_ref_tool, over="items")
        b.refresh("profiles", strict=True)
        b.run(_consumer_tool, over="items", into="consumer", reference="profiles", strict=True)
        b._release_cached_handles(drop_warm_conn=True)

        # Prime warm connection with `consumer_status` bound as `done`.
        with b.core._read_rev() as rev, b.core._read_cursor(rev, targets=["consumer_status"]) as con:
            assert con.execute("SELECT DISTINCT state FROM consumer_status").fetchall() == [("done",)]
        assert b.core._idle_binds
        warm = b.core._idle_binds[-1]
        assert "consumer_status" in warm.state.bound_names

        # Unpublish `profiles` solely inside `_laceleaf_recipes` (no other relation descriptor changes).
        with b.core.catalog.write() as tx:
            rdesc = tx.relations["_laceleaf_recipes"]
            new_pub = {ns: dict(m) for ns, m in dict(rdesc.meta["published"]).items()}
            new_pub["main"].pop("profiles", None)
            tx.set_relation(replace(rdesc, meta={**rdesc.meta, "published": new_pub}))

        with b.core._read_rev() as rev, b.core._read_cursor(rev, targets=["consumer_status"]) as con:
            assert con.execute("SELECT DISTINCT state FROM consumer_status").fetchall() == [("out_of_date",)]
        assert b.core._idle_binds[-1] is warm


def test_a_refresh_binds_each_status_view_once_per_connection(tmp_path, monkeypatch):
    """A sync no longer drops every status view: one is rebound when its SQL changes, not on every write."""
    bound = Counter()
    real = core_bind._bind_relation_view

    def counting(core, con, rev, name, *args, **kwargs):
        bound[name] += 1
        return real(core, con, rev, name, *args, **kwargs)

    @laceleaf.tool(columns={"v": str})
    def tag(row):
        return {"v": "x"}

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("items", [{"id": i} for i in range(5)], key="id")
        for i in range(5):
            b.define(f"s{i}", tag, over="items" if i == 0 else f"SELECT * FROM s{i - 1}")
        monkeypatch.setattr(core_bind, "_bind_relation_view", counting)
        b.refresh()
    assert max(bound[f"s{i}_status"] for i in range(5)) <= 4, dict(bound)


def test_a_status_view_whose_sql_is_unchanged_is_not_created_again(tmp_path):
    """The first sync after a cold bind already knows each status view's SQL, so an unrelated write keeps the view."""
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("docs", [{"id": 1, "text": "t1"}], key="id")
        b.add_table("other", [{"id": 1}], key="id")
        b.define("short", fakes.summarize(model="m"), over="docs")
        b.refresh()
        _drain_pool(b)
        b.core.query_rows("SELECT * FROM short_status")
        warm = b.core._idle_binds[-1]
        # Equal copies of the recorded SQL: creating a view again would replace them.
        before = {n: sql[:1] + sql[1:] for n, sql in warm.state.view_sql.items() if n.endswith("_status")}
        assert before
        warm.state.view_sql.update(before)
        b.core.write_keyed("other", [{"id": 2}], keys=["id"])
        assert [r["state"] for r in b.core.query_rows("SELECT state FROM short_status")] == ["done"]
        assert b.core._idle_binds[-1] is warm
        assert all(warm.state.view_sql[n] is sql for n, sql in before.items())


def test_a_warm_read_at_the_same_revision_rechecks_an_unchecked_status_view_first(tmp_path, monkeypatch):
    """A scoped read after a write leaves a status view unchecked; the next read that needs it, at the
    same revision, syncs the warm connection (rechecking it) instead of taking the no-sync shortcut."""
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("docs", [{"id": 1, "text": "t1"}], key="id")
        b.add_table("other", [{"id": 1}], key="id")
        b.define("short", fakes.summarize(model="m"), over="docs")
        b.refresh()
        b._release_cached_handles(drop_warm_conn=True)

        def read(name):
            with b.core._read_rev() as rev, b.core._read_cursor(rev, targets=[name]) as c:
                return c.execute(f"SELECT * FROM {name}").fetchall()

        read("short_status")
        b.core.write_keyed("other", [{"id": 2}], keys=["id"])
        bound_views, _ = _install_bind_spies(monkeypatch)
        read("other")
        assert bound_views == ["other"]   # the status view is kept without being recomputed
        assert "short_status" in b.core._idle_binds[-1].state.unchecked
        assert [r[1] for r in read("short_status")] == ["done"]
        assert any(n.endswith("_status") for n in bound_views)
        assert "short_status" not in b.core._idle_binds[-1].state.unchecked


def test_citation_views_sig_skips_data_only_and_rebinds_on_new_citer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`bind_citation_views` runs when a new citing table is added, and skips on data-only appends."""
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("items", [{"id": 1, "v": "v1"}], key="id")
        b._release_cached_handles(drop_warm_conn=True)
        with b.core._read_rev() as rev, b.core._read_cursor(rev) as con:
            assert con.execute("SELECT count(*) FROM citations").fetchone() == (0,)

        cite_binds = 0
        orig_cite = citations_sql.bind_citation_views

        def _spy_cite(*args: Any, **kwargs: Any) -> None:
            nonlocal cite_binds
            cite_binds += 1
            return orig_cite(*args, **kwargs)

        monkeypatch.setattr(citations_sql, "bind_citation_views", _spy_cite)

        # Data-only write to non-citing table skips bind_citation_views on the warm read cursor.
        b.core.write_keyed("items", [{"id": 1, "v": "alpha and beta"}], keys=["id"])
        cite_binds = 0
        with b.core._read_rev() as rev, b.core._read_cursor(rev, targets=["citations"]) as con:
            assert con.execute("SELECT count(*) FROM citations").fetchone() == (0,)
        assert cite_binds == 0

        # Adding a citing table invalidates signature and rebinds main.citations.
        u_ref = b.core.query_rows("SELECT unit_ref FROM items WHERE id = 1")[0]["unit_ref"]
        c1 = b.core.cite(u_ref, "alpha", field="v")
        b.core.write_keyed("notes", [{"id": 1, "cite": c1}], keys=["id"], cite_columns=["cite"])
        with b.core._read_rev() as rev, b.core._read_cursor(rev, targets=["citations"]) as con:
            assert con.execute("SELECT quote FROM citations").fetchall() == [("alpha",)]
        assert cite_binds == 1

        # Data-only append to existing citing table skips bind_citation_views yet surfaces new cites.
        c2 = b.core.cite(u_ref, "beta", field="v")
        b.core.write_keyed("notes", [{"id": 2, "cite": c2}], keys=["id"], mode="append", cite_columns=["cite"])
        cite_binds = 0
        with b.core._read_rev() as rev, b.core._read_cursor(rev, targets=["citations"]) as con:
            assert sorted(r[0] for r in con.execute("SELECT quote FROM citations").fetchall()) == ["alpha", "beta"]
        assert cite_binds == 0


def test_removing_uses_citations_on_same_schema_view_refreshes_main_citations(tmp_path: Path) -> None:
    """Removing `uses_citations` from a view (same schema) updates `main.citations` on warm sync."""
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("items", [{"id": 1, "text": "alpha"}], key="id")
        item_ref = b.core.query_rows("SELECT unit_ref FROM items WHERE id = 1")[0]["unit_ref"]
        b.core.save_view("v_gate", "SELECT id FROM items WHERE EXISTS (SELECT 1 FROM citations) OR id = 1")
        with b.core._read_rev() as rev:
            pin = pin_inputs(rev, sources=["v_gate"])
        c = b.core.cite(item_ref, "alpha", field="text")
        b.core.publish_derived("citer", [{"cite": c}], pin=pin, cite_columns=["cite"])

        # While `v_gate` uses `citations`, dependent layer `citer` is deferred and excluded from `main.citations`.
        with b.core._read_rev() as rev, b.core._read_cursor(rev, targets=["citations"]) as con:
            assert con.execute("SELECT cite FROM citations").fetchall() == []
        assert b.core._idle_binds
        warm = b.core._idle_binds[-1]
        assert warm.state.citations_bound

        # Edit `v_gate` to drop `uses_citations` with the exact same output schema `(id BIGINT)`.
        b.core.save_view("v_gate", "SELECT id FROM items WHERE id = 1")
        with b.core._read_rev() as rev, b.core._read_cursor(rev, targets=["citations"]) as con:
            assert con.execute("SELECT cite FROM citations").fetchall() == [(c.ref,)]
        assert b.core._idle_binds[-1] is warm


def test_a_dropped_cited_table_leaves_no_evidence_view_when_its_name_is_reused(tmp_path: Path) -> None:
    """Nothing reads between the drop and the new table, so one sync sees the name change from cited to plain."""
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("claims", [{"id": 1, "cite": None}], key="id", types={"cite": laceleaf.Citation})
        assert b.sql("SELECT * FROM claims_evidence").fetchall() == []
        b.drop("claims")
        b.add_table("claims", [{"id": 2, "cite": "ordinary text"}], key="id")
        with pytest.raises(LaceleafError) as exc:
            b.sql("SELECT * FROM claims_evidence").fetchall()
        assert exc.value.code == "invalid_sql"


def _spy_evidence_ddl(monkeypatch):
    """Wrap `citations_sql.bind_evidence_view` to record every SQL DDL statement it executes."""
    executed: list[tuple[str, str]] = []
    real = citations_sql.bind_evidence_view

    class _ProxyCon:
        def __init__(self, con, owner):
            self._con = con
            self._owner = owner

        def execute(self, sql, *args, **kwargs):
            executed.append((self._owner, sql))
            return self._con.execute(sql, *args, **kwargs)

    def wrapped(con, name, desc, view_sql=None):
        return real(_ProxyCon(con, name), name, desc, view_sql=view_sql)

    monkeypatch.setattr(citations_sql, "bind_evidence_view", wrapped)
    return executed


def test_evidence_view_skips_ddl_on_direct_rebind_and_mat_dematerialization(tmp_path, monkeypatch):
    """Warm direct rebinds (parts-only) and `$mat` dematerializations keep `<name>_evidence` without redundant DDL,
    and queries immediately see newly added rows and citations."""
    @laceleaf.tool(columns={"v": str})
    def tag_cited(row):
        return {"v": row["text"], "cite": row.cite(label=f"lbl:{row['text']}")}

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("docs", [{"id": 1, "text": "alpha"}, {"id": 2, "text": "beta"}], key="id")
        refs = {r["id"]: r["unit_ref"] for r in b.core.query_rows("SELECT id, unit_ref FROM docs")}
        c1 = b.core.cite(refs[1], "alpha", field="text", label="L1")
        b.core.write_keyed("l1", [{"id": 1, "cite": c1}], keys=["id"], cite_columns=["cite"])

        # Prime warm read connection with `l1` and `l1_evidence` bound.
        b._release_cached_handles(drop_warm_conn=True)
        with b.core._read_rev() as rev, b.core._read_cursor(rev, targets=["l1_evidence"]) as con:
            assert con.execute("SELECT label, cite FROM l1_evidence").fetchall() == [("L1", c1.ref)]
        assert b.core._idle_binds
        warm = b.core._idle_binds[-1]
        assert citations_sql.evidence_view_key("l1") in warm.state.view_sql

        executed = _spy_evidence_ddl(monkeypatch)

        # Direct rebind (append a new row + new citation with identical schema and cite_columns).
        c2 = b.core.cite(refs[2], "beta", field="text", label="L2")
        b.core.write_keyed("l1", [{"id": 2, "cite": c2}], keys=["id"], mode="append", cite_columns=["cite"])
        executed.clear()
        with b.core._read_rev() as rev, b.core._read_cursor(rev, targets=["l1_evidence"]) as con:
            rows = sorted(con.execute("SELECT label, cite FROM l1_evidence").fetchall())
        assert rows == [("L1", c1.ref), ("L2", c2.ref)]
        assert b.core._idle_binds[-1] is warm
        assert [owner for owner, _ in executed if owner == "l1"] == []

        # Materialized `$mat` derived layer: upstream data-only change dematerializes `d1` (`mat_dirty`) without
        # recreating `d1_evidence`, and `d1_evidence` immediately reflects the updated live rows.
        b.run(tag_cited, over="docs", into="d1")
        assert len(b["d1"].fetchall()) == 2   # materializes `_laceleaf."d1$mat"` on the warm connection
        b._release_cached_handles(drop_warm_conn=True)
        mat_entry = next(e for e in b.core._idle_binds if "d1" in e.state.mat_names)
        assert citations_sql.evidence_view_key("d1") in mat_entry.state.view_sql

        # Data-only edit on upstream `docs` (remove id=2): `d1` itself is unchanged in catalog (`mat_dirty`).
        b.add_table("docs", [{"id": 1, "text": "alpha"}], key="id", mode="replace")
        executed.clear()
        with b.core._read_rev() as rev, b.core._read_cursor(rev, targets=["d1_evidence"]) as con:
            labels = sorted(lbl for (lbl,) in con.execute("SELECT label FROM d1_evidence").fetchall())
        assert labels == ["lbl:alpha"]
        assert [owner for owner, _ in executed if owner == "d1"] == []


def test_evidence_view_rebinds_on_structural_change_drop_and_scoped_sync(tmp_path, monkeypatch):
    """Schema / `cite_columns` changes, drops, and out-of-closure scoped syncs evict and cleanly rebind `<name>_evidence`."""
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("docs", [{"id": 1, "text": "alpha"}, {"id": 2, "text": "beta"}], key="id")
        b.add_table("other", [{"id": 1}], key="id")
        refs = {r["id"]: r["unit_ref"] for r in b.core.query_rows("SELECT id, unit_ref FROM docs")}
        c1 = b.core.cite(refs[1], "alpha", field="text", label="L1")
        c2 = b.core.cite(refs[2], "beta", field="text", label="L2")
        b.core.write_keyed("l1", [{"id": 1, "cite": c1}], keys=["id"], cite_columns=["cite"])

        b._release_cached_handles(drop_warm_conn=True)
        with b.core._read_rev() as rev, b.core._read_cursor(rev, targets=["l1_evidence"]) as con:
            assert con.execute("SELECT label, cite FROM l1_evidence").fetchall() == [("L1", c1.ref)]
        warm = b.core._idle_binds[-1]

        executed = _spy_evidence_ddl(monkeypatch)

        # 1. Structural change: add a second citation column `cite2`.
        b.core.write_keyed(
            "l1",
            [{"id": 1, "cite": c1, "cite2": c2}],
            keys=["id"],
            mode="replace",
            cite_columns=["cite", "cite2"],
        )
        executed.clear()
        with b.core._read_rev() as rev, b.core._read_cursor(rev, targets=["l1_evidence"]) as con:
            rows = sorted(con.execute("SELECT label, cite FROM l1_evidence").fetchall())
        assert rows == [("L1", c1.ref), ("L2", c2.ref)]
        assert [owner for owner, _ in executed if owner == "l1"] == ["l1"]
        assert b.core._idle_binds[-1] is warm

        # 2. Parts-only change on `l1` followed by a scoped sync for `other` (`l1` outside closure):
        #    `l1_evidence` MUST be dropped and evicted (no dangling view if `l1` is later dropped and reused).
        b.core.write_keyed(
            "l1",
            [{"id": 2, "cite": c2, "cite2": None}],
            keys=["id"],
            mode="append",
            cite_columns=["cite", "cite2"],
        )
        with b.core._read_rev() as rev, b.core._read_cursor(rev, targets=["other"]) as con:
            assert con.execute("SELECT id FROM other").fetchall() == [(1,)]
        assert "l1" not in warm.state.bound_names
        assert citations_sql.evidence_view_key("l1") not in warm.state.view_sql

        # Drop `l1` and recreate without `cite_columns`: no stale `l1_evidence` may remain.
        b.drop("l1")
        b.add_table("l1", [{"id": 10, "note": "plain"}], key="id")
        with pytest.raises(laceleaf.LaceleafError) as exc:
            b.sql("SELECT * FROM l1_evidence").fetchall()
        assert exc.value.code == "invalid_sql"


def test_evidence_view_cache_invalidates_on_drop_schema_cascade_and_project_shadowing(tmp_path, monkeypatch):
    """Project shadowing uses distinct cache keys, and `DROP SCHEMA CASCADE` evicts cached project evidence views."""
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("docs", [{"id": 1, "text": "root"}, {"id": 2, "text": "alice1"}, {"id": 3, "text": "alice2"}], key="id")
        refs = {r["id"]: r["unit_ref"] for r in b.core.query_rows("SELECT id, unit_ref FROM docs")}
        c_root = b.core.cite(refs[1], "root", field="text", label="ROOT")
        c_a1 = b.core.cite(refs[2], "alice1", field="text", label="A1")
        c_a2 = b.core.cite(refs[3], "alice2", field="text", label="A2")

        b.core.write_keyed("l1", [{"id": 1, "cite": c_root}], keys=["id"], cite_columns=["cite"])
        b.snapshot("before_alice")

        b.project("alice")
        b.core.write_keyed("alice.l1", [{"id": 1, "cite": c_a1}], keys=["id"], cite_columns=["cite"])

        b._release_cached_handles(drop_warm_conn=True)
        with b.core._read_rev() as rev, b.core._read_cursor(rev, targets=["l1_evidence", "alice.l1_evidence"]) as con:
            assert con.execute("SELECT label FROM main.l1_evidence").fetchall() == [("ROOT",)]
            assert con.execute("SELECT label FROM alice.l1_evidence").fetchall() == [("A1",)]
        warm = b.core._idle_binds[-1]
        assert citations_sql.evidence_view_key("l1") in warm.state.view_sql
        assert citations_sql.evidence_view_key("alice.l1") in warm.state.view_sql

        executed = _spy_evidence_ddl(monkeypatch)

        # Direct rebind on shadowed `alice.l1`: 0 redundant DDL, `alice.l1_evidence` sees A1+A2, `main.l1_evidence` unchanged.
        b.core.write_keyed("alice.l1", [{"id": 2, "cite": c_a2}], keys=["id"], mode="append", cite_columns=["cite"])
        executed.clear()
        with b.core._read_rev() as rev, b.core._read_cursor(rev, targets=["l1_evidence", "alice.l1_evidence"]) as con:
            assert con.execute("SELECT label FROM main.l1_evidence").fetchall() == [("ROOT",)]
            assert sorted(r[0] for r in con.execute("SELECT label FROM alice.l1_evidence").fetchall()) == ["A1", "A2"]
        assert executed == []
        assert b.core._idle_binds[-1] is warm

        # Sync warm connection back to `before_alice` -> executes `DROP SCHEMA IF EXISTS "alice" CASCADE`.
        with b.core.catalog.read("before_alice") as old_rev, b.core._read_cursor(old_rev, targets=["l1_evidence"]) as con:
            assert con.execute("SELECT label FROM main.l1_evidence").fetchall() == [("ROOT",)]
        assert b.core._idle_binds[-1] is warm
        assert "alice" not in warm.state.schemas
        assert citations_sql.evidence_view_key("alice.l1") not in warm.state.view_sql
        assert citations_sql.evidence_view_key("l1") in warm.state.view_sql

        # Sync warm connection forward again -> `alice.l1_evidence` MUST be recreated cleanly (cache was evicted).
        executed.clear()
        with b.core._read_rev() as rev, b.core._read_cursor(rev, targets=["alice.l1_evidence"]) as con:
            assert sorted(r[0] for r in con.execute("SELECT label FROM alice.l1_evidence").fetchall()) == ["A1", "A2"]
        assert [owner for owner, _ in executed if owner == "alice.l1"] == ["alice.l1"]
        assert citations_sql.evidence_view_key("alice.l1") in warm.state.view_sql


def test_offline_attached_views_bypass_cache_without_poisoning_subsequent_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A connection bound while an attachment is offline is never kept, reads of local tables (in a project too) still
    work, and the attached views read again once it is back."""
    monkeypatch.setenv("LACELEAF_REMOTE_CACHE", str(tmp_path / "cache"))
    remote_dir = tmp_path / "remote"
    url = remote_dir.as_uri()

    with laceleaf.open(tmp_path / "src", create=True) as src:
        src.add_table("facts", [{"id": 1, "val": "hello"}], key="id")
        src.publish(url)

    with laceleaf.open(tmp_path / "consumer", create=True) as b:
        b.add_table("local_tbl", [{"id": 1, "name": "ok"}], key="id")
        b.attach("ext", url)
        b.save_view("ext_view", "SELECT id, val FROM ext.facts")
        b.project("alice")

        # Online read via `_read_cursor` succeeds and warms the pool.
        with b.core._read_rev() as rev, b.core._read_cursor(rev) as con:
            assert con.execute("SELECT val FROM ext_view").fetchall() == [("hello",)]
        assert b.core._idle_binds

        # Simulate offline remote + uncached read DB so attach.bind_attached records an error.
        backup_dir = tmp_path / "remote_backup"
        shutil.move(str(remote_dir), str(backup_dir))
        shutil.rmtree(tmp_path / "cache", ignore_errors=True)
        # Drop idle pooled conns so next bind attempts to attach from remote and hits offline error.
        _drain_pool(b)

        # The first offline read discovers the error and the second already knows it: both must create alice's schema.
        for _ in range(2):
            with b.core._read_rev() as rev, b.core._read_cursor(rev, project="alice", targets=["local_tbl"]) as con:
                assert con.execute("SELECT name FROM local_tbl").fetchall() == [("ok",)]
            assert "ext" in attach._state(b.core).errors
            assert b.core._idle_binds == []
        with b.core._read_rev() as rev, b.core._read_cursor(rev) as con:
            assert con.execute("SELECT name FROM local_tbl").fetchall() == [("ok",)]
        assert "ext_view" in attach._state(b.core).offline_views
        # Offline state must NOT be pooled into `_idle_binds`.
        assert b.core._idle_binds == []

        b.add_table("w1", [{"id": 1}], key="id")
        assert b.sql("SELECT name FROM local_tbl").fetchall() == [("ok",)]

        # Restore remote: recovery read clears attach errors, and subsequent reads repopulate `_idle_binds`.
        shutil.move(str(backup_dir), str(remote_dir))
        with b.core._read_rev() as rev, b.core._read_cursor(rev) as con:
            assert con.execute("SELECT val FROM ext_view").fetchall() == [("hello",)]
        assert not attach._state(b.core).errors
        assert not attach._state(b.core).offline_views
        with b.core._read_rev() as rev, b.core._read_cursor(rev) as con:
            assert con.execute("SELECT val FROM ext_view").fetchall() == [("hello",)]
        assert b.core._idle_binds
        b.add_table("w2", [{"id": 1}], key="id")
        assert b.sql("SELECT val FROM ext_view").fetchall() == [("hello",)]


def test_scoped_bind_to_full_read_includes_empty_registered_project_schema(tmp_path: Path) -> None:
    """A full read after a scoped bind exposes empty registered project schemas."""
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.snapshot("before_alice")
        b.project("alice")
        b.save_view("c", "SELECT * FROM citations")

        warm_schemas = b.core.query_rows("SELECT schema_name FROM information_schema.schemata ORDER BY 1")
        with b.core._read_rev() as rev:
            cold = core_bind.bind_connection(b.core, rev)
            try:
                cold_schemas = [
                    {"schema_name": row[0]}
                    for row in cold.execute("SELECT schema_name FROM information_schema.schemata ORDER BY 1").fetchall()
                ]
            finally:
                cold.close()
        assert {"schema_name": "alice"} in warm_schemas
        assert warm_schemas == cold_schemas

        # Reading an earlier snapshot before `alice` existed drops the removed schema from the warm connection.
        with b.core.catalog.read("before_alice") as old_rev:
            old_schemas = b.core.query_rows("SELECT schema_name FROM information_schema.schemata ORDER BY 1", rev=old_rev)
        assert {"schema_name": "alice"} not in old_schemas


def test_scoped_project_internal_binds_do_not_bind_sibling_project_views(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Scoped binds and internal Core writes for `desk.bob` never bind sibling `desk.alice.*` views."""
    src = tmp_path / "files"
    src.mkdir()
    for fname, body in [("a1.txt", "A1"), ("a2.txt", "A2"), ("b1.txt", "B1"), ("b2.txt", "B2")]:
        (src / fname).write_text(body)

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_files("docs", list(src.glob("*.txt")), root=src)
        desk = b.project("desk")
        desk.define("ocr", _ocr_file, over="docs")
        desk.define("feed", _feed_file, over="docs", using="ocr")
        alice = desk.project("alice", files="SELECT file FROM docs WHERE file LIKE 'a%'")
        bob = desk.project("bob", files="SELECT file FROM docs WHERE file LIKE 'b%'")

        alice.refresh()
        bob.refresh()
        assert sorted(v for v, in alice.sql("SELECT feed_val FROM feed").fetchall()) == ["A1@ocr|feed", "A2@ocr|feed"]
        assert sorted(v for v, in bob.sql("SELECT feed_val FROM feed").fetchall()) == ["B1@ocr|feed", "B2@ocr|feed"]

        # Record every view created by `_bind_relation_view` during scoped bob sync and internal bob writes.
        bound_views: list[str] = []
        orig_bind_rel = core_bind._bind_relation_view

        def _spy_bind_rel(core: Any, con: Any, rev: Any, name: str, *args: Any, **kwargs: Any) -> bool:
            bound_views.append(name)
            return orig_bind_rel(core, con, rev, name, *args, **kwargs)

        monkeypatch.setattr(core_bind, "_bind_relation_view", _spy_bind_rel)

        # 1. Fresh scoped bind for `desk.bob.feed` binds ZERO `desk.alice.*` views.
        _drain_pool(b)
        bound_views.clear()
        with b.core._read_rev() as rev, b.core._read_cursor(rev, project="desk.bob", targets=["desk.bob.feed"]) as con:
            assert sorted(v for v, in con.execute("SELECT feed_val FROM feed").fetchall()) == [
                "B1@ocr|feed",
                "B2@ocr|feed",
            ]
        assert not any(n.startswith("desk.alice.") for n in bound_views), bound_views
        assert b.core._idle_binds
        warm = b.core._idle_binds[-1]
        assert not any(n.startswith("desk.alice.") for n in warm.state.bound_names)

        # 2. Even if `desk.alice.feed_status` was previously bound, updating `docs` and syncing `desk.bob.feed`
        #    drops stale `desk.alice.*` views instead of rebinding them.
        with b.core._read_rev() as rev, b.core._read_cursor(rev, targets=["desk.alice.feed_status"]) as con:
            assert con.execute("SELECT DISTINCT state FROM desk__alice.feed_status").fetchall() == [("done",)]
        assert "desk.alice.feed_status" in warm.state.bound_names

        (src / "b3.txt").write_text("B3")
        with laceleaf.open(tmp_path / "b") as writer:
            writer.add_files("docs", list(src.glob("*.txt")), root=src)

        bound_views.clear()
        with b.core._read_rev() as rev, b.core._read_cursor(rev, project="desk.bob", targets=["desk.bob.feed"]) as con:
            assert len(con.execute("SELECT * FROM feed").fetchall()) == 2
        assert not any(n.startswith("desk.alice.") for n in bound_views), bound_views
        assert "desk.alice.feed_status" not in warm.state.bound_names

        # 3. Internal `save_view` and `publish_derived` in `desk.bob` never bind `desk.alice.*`.
        bound_views.clear()
        b.core.save_view("desk.bob.bob_summary", "SELECT count(*) AS n FROM feed")
        with b.core._read_rev() as rev:
            pin = pin_inputs(rev, sources=["desk.bob.feed"])
        b.core.publish_derived(
            "desk.bob.bob_layer",
            [{"note": "ok"}],
            pin=pin,
        )
        assert not any(n.startswith("desk.alice.") for n in bound_views), bound_views
        assert bob.sql("SELECT n FROM bob_summary").fetchone() == (2,)
        assert bob.sql("SELECT note FROM bob_layer").fetchall() == [("ok",)]
        # Verify breaking a dependent view in save_view still raises invalid_sql cleanly.
        with pytest.raises(LaceleafError) as exc:
            b.core.save_view("desk.bob.bob_summary", "SELECT nonexistent_col FROM feed")
        assert exc.value.code == "invalid_sql"


def _make_scoped_perf_bucket(tmp_path: Path) -> laceleaf.Bucket:
    from laceleaf.units import Citation

    @laceleaf.tool(columns={"note": str, "c": Citation}, version=1)
    def _cite_item(row: Any) -> dict[str, Any]:
        return {"note": f"n:{row['text']}", "c": row.cite()}

    b = laceleaf.open(tmp_path / "b", create=True)
    b.add_table("items", [{"id": 1, "text": "alpha"}, {"id": 2, "text": "beta"}], key="id")
    b.add_table("side_tbl", [{"id": 1, "extra": "s1"}, {"id": 2, "extra": "s2"}], key="id")
    b.save_view("v_extra", "SELECT id, text FROM items")
    b.save_view("v_cites", "SELECT * FROM citations")
    b.run(_tag_row, over="items", into="layer_a")
    b.define("cited_stage", _cite_item, over="items")
    b.refresh()
    b.project("alice")
    b.core.save_view("alice.v_alice", "SELECT id, text FROM items")
    return b


def test_scoped_run_inputs_skip_unrelated_views_and_citations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On a cold bucket, the reads a run makes of its inputs, carried citations bind only the
    relations they query."""
    from laceleaf.pipeline.inputs import (
        _carried_refs_for_units,
        _read_inputs,
        _resolve_carried_values,
        _verify_carried_cites_for_group,
    )

    unrelated = {
        "v_extra", "v_cites", "layer_a", "layer_a_status",
        "alice.v_alice", "cited_stage", "cited_stage_status",
    }
    with _make_scoped_perf_bucket(tmp_path) as b:
        item1_ref = str(b.core.query_rows("SELECT unit_ref FROM items WHERE id = 1")[0]["unit_ref"])
        cited_row = b.core.query_rows("SELECT unit_ref, c FROM cited_stage ORDER BY id")[0]
        cited1_ref, cited1_cite = str(cited_row["unit_ref"]), str(cited_row["c"])
        cited_owner = cited1_ref.partition(":")[0]
        bound_views, cite_binds = _install_bind_spies(monkeypatch)

        _drain_pool(b)
        bound_views.clear()
        with b.core._read_rev() as rev:
            got = _read_inputs(b.core, rev, "items", {}, [item1_ref])
        assert list(got) == [item1_ref] and got[item1_ref][0]["text"] == "alpha"
        assert set(bound_views) == {"items"} and cite_binds[0] == 0
        assert not b.core._idle_binds[-1].state.citations_bound

        _drain_pool(b)
        bound_views.clear()
        with b.core._read_rev() as rev:
            got_ref = _read_inputs(b.core, rev, "items", {"side_tbl": "id"}, [item1_ref])
        assert got_ref[item1_ref][1]["side_tbl"][0]["extra"] == "s1"
        assert set(bound_views) == {"items", "side_tbl"} and not (set(bound_views) & unrelated)
        assert cite_binds[0] == 0

        _drain_pool(b)
        bound_views.clear()
        with b.core._read_rev() as rev:
            carried = _carried_refs_for_units(b.core, rev, [cited1_ref])
        assert carried == {cited1_ref: {cited1_cite}}
        assert cited_owner in bound_views and not (set(bound_views) & unrelated)
        assert cite_binds[0] == 0 and not b.core._idle_binds[-1].state.citations_bound

        _drain_pool(b)
        bound_views.clear()
        with b.core._read_rev() as rev:
            verified = _verify_carried_cites_for_group(b.core, rev, [cited1_ref], [cited1_cite])
        assert verified == {cited1_cite}
        assert cited_owner in bound_views and not (set(bound_views) & unrelated)
        assert cite_binds[0] == 0 and not b.core._idle_binds[-1].state.citations_bound

        entity, _, version = item1_ref.rpartition(".")
        chunk_ref = f"{entity}~text:0-3.{version}"
        _drain_pool(b)
        bound_views.clear()
        with b.core._read_rev() as rev:
            carried_vals = _resolve_carried_values(
                b.core, rev, None, chunk_ref, {"unit_ref": chunk_ref}, {"id": "BIGINT", "char_start": "BIGINT"}
            )
        assert carried_vals == {"id": 1, "char_start": 0}
        assert set(bound_views) == {"items"} and cite_binds[0] == 0
        assert not b.core._idle_binds[-1].state.citations_bound


def test_scoped_signature_and_prior_status_reads_bind_one_table(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Filling in a row for its signature, and reading a layer's earlier statuses (a direct run's or a recipe's),
    bind one table each."""
    from laceleaf.pipeline.signatures import _hydrate_sig_row
    from laceleaf.pipeline.status import _read_prior_status

    with _make_scoped_perf_bucket(tmp_path) as b:
        item1_ref, item2_ref = (str(r["unit_ref"]) for r in b.core.query_rows("SELECT unit_ref FROM items ORDER BY id"))
        bound_views, cite_binds = _install_bind_spies(monkeypatch)

        _drain_pool(b)
        bound_views.clear()
        with b.core._read_rev() as rev:
            hydrated = _hydrate_sig_row(b.core, rev, None, item2_ref, {"unit_ref": item2_ref})
        assert hydrated["id"] == 2 and hydrated["text"] == "beta"
        assert set(bound_views) == {"items"} and cite_binds[0] == 0
        assert not b.core._idle_binds[-1].state.citations_bound

        with b.core._read_rev() as rev:
            (stage_layer,) = [n.removeprefix("_status__") for n in rev.relations if n.startswith("_status__cited_stage_")]
        for into in ("layer_a", stage_layer):
            _drain_pool(b)
            bound_views.clear()
            with b.core._read_rev() as rev:
                prior = _read_prior_status(b.core, rev, into)
            assert set(prior) == {item1_ref, item2_ref} and all(rec["state"] == "done" for rec in prior.values())
            assert bound_views == [f"_status__{into}"] and cite_binds[0] == 0
            assert b.core._idle_binds[-1].state.bound_names == {f"_status__{into}"}


def test_scoped_files_queries_skip_unrelated_views_and_citations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`add_files`/`sync_folder` (via `_state`), `b.file_path()`, and `b.render_page()`/`_unit_row` bind only the
    queried collection/probe relations on a cold bucket and skip unrelated views, layers, projects, and citations."""
    from laceleaf.sources.files import add_files, sync_folder
    from laceleaf.storage.refs import page_ref

    drop_dir = tmp_path / "drop"
    drop_dir.mkdir()
    make_pdf(drop_dir / "a.pdf", ["Hello PDF"])
    manual_file, other_file = tmp_path / "m1.txt", tmp_path / "other.txt"
    manual_file.write_text("manual body")
    other_file.write_text("other body")

    unrelated = {
        "items", "side_tbl", "v_extra", "v_cites", "layer_a", "layer_a_status",
        "cited_stage", "cited_stage_status", "alice.v_alice",
        "other_docs", "_files__other_docs", "_file_meta__other_docs", "_probe__other_docs", "_probe_in__other_docs",
    }
    docs_expected = {"docs", "_files__docs", "_probe__docs", "_probe_in__docs"}
    with _make_scoped_perf_bucket(tmp_path) as b:
        sync_folder(b.core, "docs", drop_dir)
        add_files(b.core, "manual_docs", [manual_file], root=tmp_path)
        add_files(b.core, "other_docs", [other_file], root=tmp_path)
        doc_ref = str(b.core.query_rows("SELECT unit_ref FROM docs WHERE file = 'a.pdf'")[0]["unit_ref"])

        bound_views, cite_binds = _install_bind_spies(monkeypatch)
        cursor_calls = [0]
        orig_read_cursor = b.core._read_cursor

        def _spy_read_cursor(*args: Any, **kwargs: Any) -> Any:
            cursor_calls[0] += 1
            return orig_read_cursor(*args, **kwargs)

        monkeypatch.setattr(b.core, "_read_cursor", _spy_read_cursor)

        def _run_cold(fn: Any, expected: set[str]) -> Any:
            _drain_pool(b)
            bound_views.clear()
            cursor_calls[0] = 0
            result = fn()
            assert set(bound_views) == expected and not (set(bound_views) & unrelated)
            assert cursor_calls[0] == 1 and cite_binds[0] == 0
            assert b.core._idle_binds and not b.core._idle_binds[-1].state.citations_bound
            return result

        sync_res = _run_cold(
            lambda: sync_folder(b.core, "docs", drop_dir),
            {"_files__docs", "_file_meta__docs", "_probe__docs", "_probe_in__docs"},
        )
        assert sync_res.unchanged == 1 and sync_res.added == 0

        add_res = _run_cold(
            lambda: add_files(b.core, "manual_docs", [manual_file], root=tmp_path),
            {"_files__manual_docs", "_probe__manual_docs", "_probe_in__manual_docs"},
        )
        assert add_res.unchanged == 1 and add_res.added == 0

        path_by_name = _run_cold(lambda: b.file_path("docs", "a.pdf"), docs_expected)
        assert path_by_name.is_file()
        assert _run_cold(lambda: b.file_path(doc_ref), docs_expected) == path_by_name

        png = _run_cold(lambda: b.render_page(page_ref(doc_ref, 1), dpi=50), docs_expected)
        assert png.is_file() and png.read_bytes().startswith(b"\x89PNG")


def _make_chain_tool(idx: int, prefix: str = "v1") -> Any:
    @laceleaf.tool(columns={"val": "str"}, version=f"{prefix}-{idx}")
    def step(unit: laceleaf.Row) -> dict[str, str]:
        base = str(unit["text"]) if idx == 0 else str(unit["val"])
        return {"val": f"{prefix}:s{idx}({base})"}

    step.__name__ = f"step_{prefix}_{idx}"
    return step


def _install_perf_counters(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[Counter[str], Counter[str], dict[int, Any]]:
    """Count connection binds, per-relation view creation, and Parquet footer reads through the binding seams."""
    from laceleaf.core import bind as core_bind

    counts: Counter[str] = Counter()
    created_views: Counter[str] = Counter()
    conns: dict[int, Any] = {}

    orig_bind = core_bind.bind_connection
    orig_view = core_bind._bind_relation_view
    orig_meta = pq.read_metadata
    orig_file = pq.ParquetFile

    def counted_bind(self: Any, *args: Any, **kwargs: Any) -> Any:
        counts["bind"] += 1
        return orig_bind(self, *args, **kwargs)

    def counted_view(core: Any, con: Any, rev: Any, name: str, *args: Any, **kwargs: Any) -> bool:
        counts["create_view"] += 1
        created_views[name] += 1
        conns[id(con)] = con   # held, so id() stays unique: the distinct connections that bound anything
        return orig_view(core, con, rev, name, *args, **kwargs)

    def counted_meta(*args: Any, **kwargs: Any) -> Any:
        counts["pq_meta"] += 1
        return orig_meta(*args, **kwargs)

    def counted_file(*args: Any, **kwargs: Any) -> Any:
        counts["pq_meta"] += 1
        return orig_file(*args, **kwargs)

    monkeypatch.setattr(core_bind, "bind_connection", counted_bind)
    monkeypatch.setattr(core_bind, "_bind_relation_view", counted_view)
    monkeypatch.setattr(pq, "read_metadata", counted_meta)
    monkeypatch.setattr(pq, "ParquetFile", counted_file)
    return counts, created_views, conns


@pytest.mark.slow
def test_bind_and_refresh_views_counts_are_linear(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A 10-stage chain defines, refreshes and reopens with binds, view creations and footer reads linear in stages."""
    counts, created_views, live_conns = _install_perf_counters(monkeypatch)

    root = tmp_path / "linear10.bucket"
    b = laceleaf.open(root, create=True)
    try:
        b.add_table("items", [{"id": i, "text": f"row {i}"} for i in range(10)], key="id")

        counts.clear()
        created_views.clear()
        for i in range(10):
            src = "items" if i == 0 else f"s{i - 1}"
            b.define(f"s{i}", _make_chain_tool(i), over=f"SELECT * FROM {src}")
        assert counts["bind"] <= 20, dict(counts)
        assert counts["create_view"] <= 20, dict(counts)

        counts.clear()
        created_views.clear()
        live_conns.clear()
        b.refresh()
        assert counts["bind"] <= 30, dict(counts)
        assert counts["pq_meta"] <= 35, dict(counts)
        # Each live connection binds a stage once, and once more when the refresh rewrites that stage's view SQL
        # (its sql/bound_sql/stage_sql change once). The connections stay a small constant, so this is O(N).
        conns = len(live_conns)
        assert conns <= 4, conns
        for i in range(10):
            assert created_views[f"s{i}"] <= 2 * conns, dict(created_views)
            assert created_views[f"s{i}_status"] <= 2 * conns, dict(created_views)

        counts.clear()
        created_views.clear()
        again = b.refresh()
        assert all((rel.summary.processed, rel.summary.reused) == (0, 10) for rel in again.values())
        assert counts["bind"] == 0, dict(counts)
        assert counts["create_view"] == 0, dict(counts)
        assert all(p.state == "planned" and p.to_run == 0 and p.rerun == {} for p in b.plan().values())
        tail = "v1:s9(v1:s8(v1:s7(v1:s6(v1:s5(v1:s4(v1:s3(v1:s2(v1:s1(v1:s0(row 1))))))))))"
        assert b.sql("SELECT val FROM s9 WHERE id = 1").fetchone() == (tail,)
    finally:
        b.close()

    # Reopening a 10-stage chain from disk also binds in O(N)
    counts.clear()
    created_views.clear()
    reopened = laceleaf.open(root)
    try:
        assert reopened.sql("SELECT count(*) FROM s9").fetchone() == (10,)
        assert counts["bind"] <= 35, dict(counts)
        assert all(n == 1 for n in created_views.values()), dict(created_views)
        assert all(reopened.sql(f"SELECT DISTINCT state FROM s{i}_status").fetchall() == [("done",)] for i in range(10))
    finally:
        reopened.close()


@laceleaf.tool(columns={"sig": str})
def extract_signal(row):
    return {"sig": f"sig:{row['body']}"}


@laceleaf.tool(columns={"summary": str, "ref_count": int})
def summarize_with_ref(row):
    return {"summary": f"sum:{row['body']}", "ref_count": len(row.reference["signals"].fetchall())}


@laceleaf.tool(columns={"verdict": str})
def resolve_record(row):
    return {"verdict": f"ok:{row['summary']}"}


@laceleaf.tool(columns={"tag": str})
def audit_beat(row):
    return {"tag": f"beat:{row['summary']}"}


def _norm_rows(rows):
    return sorted(tuple(None if v is None else str(v) for v in r) for r in rows)


_REOPEN_QUERIES = {
    **{
        name: f"SELECT unit_ref, state FROM {name}"
        for name in (
            "signals_status", "doc_records_status", "editor.resolved_status", "beat_a.audit_status",
            "beat_b.audit_status", "alice.signals_status", "desk.done_docs_status",
        )
    },
    "published_desk": "SELECT id, summary, note FROM published_desk",
    "audit_rollup": "SELECT tag FROM audit_rollup",
}


def _build_multi_project_ref_bucket(root: Path) -> dict[str, list[tuple[str | None, ...]]]:
    b = laceleaf.open(root, create=True)
    try:
        b.add_table(
            "docs",
            [{"id": i, "beat": beat, "body": body}
             for i, beat, body in [(1, "alpha", "a1"), (2, "alpha", "a2"), (3, "beta", "b1"), (4, "beta", "b2")]],
            key="id",
        )
        b.add_table("overrides", [{"id": 1, "note": "n1"}, {"id": 3, "note": "n3"}], key="id")
        b.define("signals", extract_signal, over="docs")
        b.refresh("signals")

        # Ordinary layer referencing an upstream recipe (triggers deferred post_views)
        b["docs"].run(summarize_with_ref, reference="signals", into="doc_records")

        # Saved views reading the recipe-ref layer and a downstream recipe view
        b.save_view(
            "published_desk",
            "SELECT d.id, d.summary, o.note FROM doc_records d LEFT JOIN overrides o USING (id)",
        )

        # Multi-project recipes downstream of doc_records (their physical _status lands in post_views)
        editor = b.project("editor")
        editor.define("resolved", resolve_record, over="doc_records")

        beat_a = b.project("beat_a")
        beat_a.define("audit", audit_beat, over="SELECT * FROM doc_records WHERE id IN (1, 2)")

        beat_b = b.project("beat_b")
        beat_b.define("audit", audit_beat, over="SELECT * FROM doc_records WHERE id IN (3, 4)")

        b.refresh()

        b.save_view("audit_rollup", "SELECT tag FROM beat_a.audit UNION ALL SELECT tag FROM beat_b.audit")

        # A recipe selecting on another project's status view
        b.project("alice").define("signals", extract_signal, over="docs")
        b.project("desk").define(
            "done_docs",
            extract_signal,
            over="SELECT * FROM docs WHERE unit_ref IN (SELECT unit_ref FROM alice.signals_status WHERE state = 'done')",
        )
        b.refresh("desk.done_docs")
        return {name: _norm_rows(b.sql(sql).fetchall()) for name, sql in _REOPEN_QUERIES.items()}
    finally:
        b.close()


def test_reopening_binds_each_view_once_in_dependency_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Reopening a bucket with recipe references, several projects and a recipe over another project's status view
    binds one connection, creates each view once (no retry pass or offline stand-in), and reads the same rows."""
    root = tmp_path / "desk"
    expected = _build_multi_project_ref_bucket(root)
    binds: list[int] = []
    offline: list[str] = []
    views: list[str] = []
    real_bind, real_offline, real_view = core_bind.bind_connection, attach.note_offline_view, core_bind._bind_relation_view

    def spy_bind(core: Any, rev: Any, **kwargs: Any) -> Any:
        binds.append(rev.revision)
        return real_bind(core, rev, **kwargs)

    def spy_offline(core: Any, name: str, sql: str) -> bool:
        offline.append(name)
        return real_offline(core, name, sql)

    def spy_view(core: Any, con: Any, rev: Any, name: str, *args: Any, **kwargs: Any) -> bool:
        views.append(name)
        return real_view(core, con, rev, name, *args, **kwargs)

    monkeypatch.setattr(core_bind, "bind_connection", spy_bind)
    monkeypatch.setattr(attach, "note_offline_view", spy_offline)
    monkeypatch.setattr(core_bind, "_bind_relation_view", spy_view)
    with laceleaf.open(root) as b:
        rows = {name: _norm_rows(b.sql(sql).fetchall()) for name, sql in _REOPEN_QUERIES.items()}
    assert rows == expected
    assert len(binds) == 1 and offline == []
    assert len(views) == len(set(views)), views
    assert {"doc_records", "published_desk", "audit_rollup"} <= set(views)
