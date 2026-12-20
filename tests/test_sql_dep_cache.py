"""Which relations a query reads: cached per SQL and project, and worked out again when a name resolves differently."""
from __future__ import annotations

import shutil
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

import duckdb
import pytest

import laceleaf
from laceleaf.citations import sql as citations_sql
from laceleaf.core import dep_cache as core_dep_cache
from laceleaf.core import scan as core_scan
from laceleaf.core.dep_cache import extract_sql_dependencies, new_dep_con, probe_sql_dependencies, sync_dep_stubs
from laceleaf.core.engine import Core
from laceleaf.errors import LaceleafError
from laceleaf.sources import attach
from laceleaf.storage import row_types as core_schema
from laceleaf.storage.sqlite import SQLiteCatalog


def test_dep_cache_reuses_across_projects_and_bound_sql(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Same-Core _dep_cache hits across sibling projects, root, and bound_sql with zero extra probes."""
    root = tmp_path / "dep_proj"
    cat = SQLiteCatalog(root)
    core = Core(cat, root)
    probes = {"n": 0}
    orig_probe = core_dep_cache.probe_sql_dependencies

    def _counting_probe(*args: Any, **kwargs: Any) -> Any:
        probes["n"] += 1
        return orig_probe(*args, **kwargs)

    monkeypatch.setattr(core_dep_cache, "probe_sql_dependencies", _counting_probe)
    try:
        core.write_keyed("items", [{"id": 1, "v": "root"}], keys=["id"])
        core.ensure_project("p1")
        core.ensure_project("p2")

        with cat.read() as rev:
            r_p1 = extract_sql_dependencies(core, rev, "SELECT * FROM items", project="p1")
            assert probes["n"] == 1
            assert r_p1[2] == ("items",)
            bound_sql = r_p1[1]
            assert "main" in bound_sql and "items" in bound_sql

            # Sibling project and root reuse p1's entry when no shadow exists.
            assert extract_sql_dependencies(core, rev, "SELECT * FROM items", project="p2") == r_p1
            assert extract_sql_dependencies(core, rev, "SELECT * FROM items", project=None) == r_p1

            # Re-probing bound_sql in any project hits the cache with clean_sql == bound_sql.
            rb1 = extract_sql_dependencies(core, rev, bound_sql, project="p1")
            rb2 = extract_sql_dependencies(core, rev, bound_sql, project="p2")
            rb0 = extract_sql_dependencies(core, rev, bound_sql, project=None)
            assert probes["n"] == 1
            assert rb1[0] == bound_sql and rb1[1] == bound_sql and rb1[2] == ("items",)
            assert rb2 == rb1 and rb0 == rb1

            # A table function's columns can change without any relation changing, so it is probed every time.
            for _ in range(2):
                extract_sql_dependencies(core, rev, "SELECT * FROM range(3)")
            assert probes["n"] == 3

            # Nonexistent project schema never reuses another project's cache entry.
            with pytest.raises(duckdb.CatalogException):
                extract_sql_dependencies(core, rev, "SELECT * FROM items", project="no_such_proj")
    finally:
        core.close()
    assert core._dep_box[0] is None
    assert len(core._dep_cache) == 0


def test_dep_cache_project_shadowing_invalidates_and_restores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Adding and dropping a shadowing relation in p2 invalidates p2 while keeping p1 on root."""
    root = tmp_path / "dep_shadow"
    cat = SQLiteCatalog(root)
    core = Core(cat, root)
    probes = {"n": 0}
    orig_probe = core_dep_cache.probe_sql_dependencies

    def _counting_probe(*args: Any, **kwargs: Any) -> Any:
        probes["n"] += 1
        return orig_probe(*args, **kwargs)

    monkeypatch.setattr(core_dep_cache, "probe_sql_dependencies", _counting_probe)
    try:
        core.write_keyed("items", [{"id": 1, "v": "root"}], keys=["id"])
        core.ensure_project("p1")
        core.ensure_project("p2")
        with cat.read() as rev:
            assert extract_sql_dependencies(core, rev, "SELECT * FROM items", project="p1")[2] == ("items",)
            assert extract_sql_dependencies(core, rev, "SELECT * FROM items", project="p2")[2] == ("items",)
            assert probes["n"] == 1

        core.write_keyed("p2.items", [{"id": 1, "local_col": "p2_val"}], keys=["id"])
        with cat.read() as rev:
            r_p1 = extract_sql_dependencies(core, rev, "SELECT * FROM items", project="p1")
            assert r_p1[2] == ("items",) and "local_col" not in dict(r_p1[4])

            before_p2 = probes["n"]
            r_p2 = extract_sql_dependencies(core, rev, "SELECT * FROM items", project="p2")
            assert probes["n"] == before_p2 + 1
            assert r_p2[2] == ("p2.items",) and "local_col" in dict(r_p2[4])

        core.drop("p2.items")
        with cat.read() as rev:
            r_p2_back = extract_sql_dependencies(core, rev, "SELECT * FROM items", project="p2")
            assert r_p2_back[2] == ("items",) and "local_col" not in dict(r_p2_back[4])
    finally:
        core.close()


def test_oid_map_probing_tracks_evidence_citations_uncommitted_tx_and_close(tmp_path: Path) -> None:
    """Warm oid_map probing matches DuckDB dependencies across evidence views, citations, uncommitted tx, and close."""
    root = tmp_path / "oid_probe"
    cat = SQLiteCatalog(root)
    core = Core(cat, root)
    try:
        core.write_keyed("docs", [{"id": 1, "body": "alpha"}], keys=["id"])
        u_ref = core.query_rows("SELECT unit_ref FROM docs WHERE id = 1")[0]["unit_ref"]
        cite = core.cite(u_ref, "alpha", field="body")
        core.write_keyed("claims", [{"id": 1, "cite": cite}], keys=["id"], cite_columns=["cite"])

        with cat.read() as rev:
            r_ev = extract_sql_dependencies(core, rev, "SELECT * FROM claims_evidence")
            assert r_ev[2] == ("claims",) and r_ev[5] is False

            r_cite = extract_sql_dependencies(core, rev, "SELECT * FROM citations")
            assert r_cite[5] is True and citations_sql.CITATION_REGISTRY_NAME in r_cite[2]

            r_cte = extract_sql_dependencies(core,
                rev, "WITH unused AS (SELECT * FROM claims) SELECT id FROM docs"
            )
            assert r_cte[2] == ("docs",)

        with pytest.raises(RuntimeError, match="rollback"), cat.write() as tx:
            desc = tx.relations["docs"]
            tx.set_relation(replace(desc, name="fresh_tbl"))
            r_tx = extract_sql_dependencies(core, tx, "SELECT id FROM fresh_tbl")
            assert r_tx[2] == ("fresh_tbl",)
            assert dict(r_tx[4]) == {"id": "BIGINT"}
            raise RuntimeError("rollback")

        with cat.read() as rev:
            with pytest.raises(LaceleafError) as exc_gone:
                extract_sql_dependencies(core, rev, "SELECT id FROM fresh_tbl")
            assert exc_gone.value.code == "invalid_sql"
    finally:
        core.close()

    aux = core_dep_cache._DEP_AUX.get(core)
    assert aux is None or (aux.con is None and aux.oid_map is None and not aux.by_sql)


def test_dep_cache_concurrent_extract_across_projects(tmp_path: Path) -> None:
    """Concurrent extract_sql_dependencies calls across projects are thread-safe under _dep_lock."""
    root = tmp_path / "concurrent_dep"
    cat = SQLiteCatalog(root)
    core = Core(cat, root)
    try:
        core.write_keyed("items", [{"id": 1, "v": "a"}], keys=["id"])
        for i in range(4):
            core.ensure_project(f"p{i}")
        core.write_keyed("p2.items", [{"id": 1, "p2_only": "x"}], keys=["id"])

        with cat.read() as rev:
            def _worker(idx: int) -> tuple[str | None, tuple[str, ...], tuple[tuple[str, str], ...]]:
                proj = None if idx % 5 == 0 else f"p{idx % 4}"
                res = extract_sql_dependencies(core, rev, "SELECT * FROM items", project=proj)
                return proj, res[2], res[4]

            with ThreadPoolExecutor(max_workers=6) as pool:
                results = list(pool.map(_worker, range(40)))

        for proj, deps, schema in results:
            if proj == "p2":
                assert deps == ("p2.items",) and "p2_only" in dict(schema)
            else:
                assert deps == ("items",) and "p2_only" not in dict(schema)
    finally:
        core.close()


def test_already_qualified_sql_is_not_rebuilt_from_its_parse_tree(tmp_path: Path) -> None:
    """SQL whose tables already name their schema comes back as written, without a json_deserialize_sql round trip."""
    ran: list[str] = []

    class RecordingCon:
        def execute(self, sql: str, *args: Any) -> Any:
            ran.append(sql)
            return con.execute(sql, *args)

    con = new_dep_con(tmp_path)
    try:
        con.execute("CREATE TABLE main.items (id BIGINT)")
        bound_keys = {("main", "items"): ("main", "items")}
        recording: Any = RecordingCon()
        sql = "SELECT id FROM main.items"
        assert core_dep_cache.qualify_view_sql(recording, sql, project=None, bound_keys=bound_keys) == (sql, True, ())
        assert ran and not any("json_deserialize_sql" in stmt for stmt in ran)

        rebuilt, _, _ = core_dep_cache.qualify_view_sql(
            recording, "SELECT id FROM items", project=None, bound_keys=bound_keys
        )
        assert "main.items" in rebuilt and any("json_deserialize_sql" in stmt for stmt in ran)
    finally:
        con.close()


def test_dep_cache_self_shadowing_cte_follows_the_projects_own_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A CTE named after the table it reads resolves to desk's own table once there is one, even after a root probe,
    and is probed every time."""
    root = tmp_path / "cte_same_proj_shadow"
    cat = SQLiteCatalog(root)
    core = Core(cat, root)
    sql = "WITH items AS (SELECT * FROM items) SELECT * FROM items"
    probes = {"n": 0}
    orig_probe = core_dep_cache.probe_sql_dependencies

    def _counting_probe(*args: Any, **kwargs: Any) -> Any:
        probes["n"] += 1
        return orig_probe(*args, **kwargs)

    monkeypatch.setattr(core_dep_cache, "probe_sql_dependencies", _counting_probe)
    try:
        core.write_keyed("items", [{"id": 1, "root_val": "r"}], keys=["id"])
        core.ensure_project("desk")

        with cat.read() as rev:
            r_before = extract_sql_dependencies(core, rev, sql, project="desk")
            assert r_before[2] == ("items",)
            assert "root_val" in dict(r_before[4]) and "local_val" not in dict(r_before[4])
            assert "main.items" in r_before[1]
            before_repeat = probes["n"]
            assert extract_sql_dependencies(core, rev, sql, project="desk") == r_before
            assert probes["n"] == before_repeat + 1

        core.write_keyed("desk.items", [{"id": 1, "local_val": "d"}], keys=["id"])
        with cat.read() as rev:
            r_root = extract_sql_dependencies(core, rev, sql, project=None)
            assert r_root[2] == ("items",) and "main.items" in r_root[1]
            r_after = extract_sql_dependencies(core, rev, sql, project="desk")
            assert r_after[2] == ("desk.items",)
            assert "local_val" in dict(r_after[4]) and "root_val" not in dict(r_after[4])
            assert "desk.items" in r_after[1]

        core.drop("desk.items")
        with cat.read() as rev:
            r_dropped = extract_sql_dependencies(core, rev, sql, project="desk")
            assert r_dropped[2] == ("items",)
            assert "root_val" in dict(r_dropped[4]) and "local_val" not in dict(r_dropped[4])
    finally:
        core.close()


def test_dep_cache_chained_and_recursive_ctes_across_projects_and_shadow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Chained CTEs cache same-project, skip cross-project reuse, and invalidate on later shadow; recursive CTEs stay uncached."""
    root = tmp_path / "cte_chained_rec"
    cat = SQLiteCatalog(root)
    core = Core(cat, root)
    probes = {"n": 0}
    orig_probe = core_dep_cache.probe_sql_dependencies

    def _counting_probe(*args: Any, **kwargs: Any) -> Any:
        probes["n"] += 1
        return orig_probe(*args, **kwargs)

    monkeypatch.setattr(core_dep_cache, "probe_sql_dependencies", _counting_probe)
    chained_sql = "WITH a AS (SELECT * FROM items), b AS (SELECT * FROM a) SELECT * FROM b"
    rec_sql = "WITH RECURSIVE r AS (SELECT * FROM items UNION ALL SELECT * FROM r WHERE FALSE) SELECT * FROM r"
    rec_shadow_sql = (
        "WITH RECURSIVE items AS (SELECT * FROM items UNION ALL SELECT * FROM items WHERE FALSE) SELECT * FROM items"
    )
    try:
        core.write_keyed("items", [{"id": 1, "root_val": "r"}], keys=["id"])
        core.ensure_project("desk")

        with cat.read() as rev:
            # Chained CTE: root probe does not get reused across projects by desk, but desk caches for itself.
            r_root = extract_sql_dependencies(core, rev, chained_sql, project=None)
            assert r_root[2] == ("items",) and "root_val" in dict(r_root[4])
            assert probes["n"] == 1

            r_desk1 = extract_sql_dependencies(core, rev, chained_sql, project="desk")
            assert r_desk1[2] == ("items",) and "root_val" in dict(r_desk1[4])
            assert probes["n"] == 2

            # Same-project repeat hits desk's cache (0 extra probes).
            assert extract_sql_dependencies(core, rev, chained_sql, project="desk") == r_desk1
            assert probes["n"] == 2

            # Recursive CTEs resolve root items before desk.items exists.
            rr1 = extract_sql_dependencies(core, rev, rec_sql, project="desk")
            assert rr1[2] == ("items",) and "root_val" in dict(rr1[4]) and "main.items" in rr1[1]
            rrs1 = extract_sql_dependencies(core, rev, rec_shadow_sql, project="desk")
            assert rrs1[2] == ("items",) and "root_val" in dict(rrs1[4]) and "main.items" in rrs1[1]
            for repeat_sql, first in ((rec_sql, rr1), (rec_shadow_sql, rrs1)):
                before_repeat = probes["n"]
                assert extract_sql_dependencies(core, rev, repeat_sql, project="desk") == first
                assert probes["n"] == before_repeat + 1

        # Creating desk.items invalidates desk's cached chained CTE and switches both chained and recursive CTEs.
        core.write_keyed("desk.items", [{"id": 1, "local_val": "d"}], keys=["id"])
        with cat.read() as rev:
            before_shadow = probes["n"]
            r_desk2 = extract_sql_dependencies(core, rev, chained_sql, project="desk")
            assert probes["n"] == before_shadow + 1
            assert r_desk2[2] == ("desk.items",)
            assert "local_val" in dict(r_desk2[4]) and "root_val" not in dict(r_desk2[4])
            assert "desk.items" in r_desk2[1]

            # Root stays on root items.
            r_root2 = extract_sql_dependencies(core, rev, chained_sql, project=None)
            assert r_root2[2] == ("items",) and "root_val" in dict(r_root2[4])

            # Recursive CTEs qualify only their base term to desk.items and see local_val.
            rr2 = extract_sql_dependencies(core, rev, rec_sql, project="desk")
            assert rr2[2] == ("desk.items",) and "local_val" in dict(rr2[4]) and "desk.items" in rr2[1]
            rrs2 = extract_sql_dependencies(core, rev, rec_shadow_sql, project="desk")
            assert rrs2[2] == ("desk.items",) and "local_val" in dict(rrs2[4]) and "desk.items" in rrs2[1]
    finally:
        core.close()


def _uncached_extract(
    core: Core, rev: Any, sql: str, *, project: str | None = None
) -> tuple[str, str, tuple[str, ...], bool, tuple[tuple[str, str], ...], bool]:
    """Reference uncached extraction on a brand-new connection, through the unpatched dep_cache functions."""
    snap = core_scan._snapshot_rev(rev)
    rels = snap.relations
    has_att = "_laceleaf_attachments" in rels or "_laceleaf_remote_meta" in rels
    con = new_dep_con(core.root / "blobs")
    try:
        clean_sql = core_schema._validate_single_select(con, sql)
        by_key, bound_keys = sync_dep_stubs(core, con, rels, {}, {"main", "_laceleaf"}, snap if has_att else None)
        return probe_sql_dependencies(core, con, rels, clean_sql, project, by_key, bound_keys)[0]
    finally:
        con.close()


def _publish_vendors(desk_path: Path, remote_dir: Path, rows: list[dict[str, Any]]) -> str:
    with laceleaf.open(desk_path, create=True) as desk:
        if "vendors" in desk.names():
            desk.drop("vendors")
        desk.add_table("vendors", rows, key="id")
        return str(desk.publish(remote_dir.as_uri())["edition"])


def test_attached_dep_cache_reuses_single_conn_and_matches_uncached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Attached buckets reuse a single dep_con, bind_attached once per att_key, cache probes, and match uncached results."""
    monkeypatch.setenv("LACELEAF_REMOTE_CACHE", str(tmp_path / "rcache"))
    remote_dir = tmp_path / "remote"
    _publish_vendors(tmp_path / "desk", remote_dir, [{"id": 1, "vendor": "Acme", "amount": 100}])

    with laceleaf.open(tmp_path / "beat", create=True) as b:
        b.add_table("beat", [{"id": 1, "vendor": "Acme"}], key="id")
        # Deliberately create a local table with the same name as attached `docs.vendors` to guard oid_map filtering.
        b.add_table("vendors", [{"id": 1, "local_only": "x"}], key="id")
        b.project("p1")
        b.attach("docs", remote_dir.as_uri())

        # Start from a cold dep_con so counts reflect attached extraction from scratch.
        with b.core._dep_lock:
            core_dep_cache._reset_dep_state(b.core, core_dep_cache._get_dep_aux(b.core), clear_cache=True)

        counts = {"new_con": 0, "bind_att": 0, "probes": 0}
        orig_new = core_dep_cache.new_dep_con
        orig_bind = attach.bind_attached
        orig_probe = core_dep_cache.probe_sql_dependencies

        def _count_new(*args: Any, **kwargs: Any) -> Any:
            counts["new_con"] += 1
            return orig_new(*args, **kwargs)

        def _count_bind(*args: Any, **kwargs: Any) -> Any:
            if len(args) >= 2 and args[1] is b.core._dep_box[0]:
                counts["bind_att"] += 1
            return orig_bind(*args, **kwargs)

        def _count_probe(*args: Any, **kwargs: Any) -> Any:
            counts["probes"] += 1
            return orig_probe(*args, **kwargs)

        monkeypatch.setattr(core_dep_cache, "new_dep_con", _count_new)
        monkeypatch.setattr(laceleaf.core.engine, "new_dep_con", _count_new)
        monkeypatch.setattr(attach, "bind_attached", _count_bind)
        monkeypatch.setattr(core_dep_cache, "probe_sql_dependencies", _count_probe)

        queries: list[tuple[str, str | None]] = [
            ("SELECT vendor, amount FROM docs.vendors", None),
            ("SELECT vendor, amount FROM docs.vendors", "p1"),
            ("SELECT b.id, v.amount FROM beat b JOIN docs.vendors v USING (vendor)", None),
            ("SELECT b.id, v.amount FROM beat b JOIN docs.vendors v USING (vendor)", "p1"),
            ("SELECT * FROM beat", None),
            ("SELECT * FROM vendors", None),
        ]

        with b.core._read_rev() as rev:
            first_results = [extract_sql_dependencies(b.core, rev, sql, project=proj) for sql, proj in queries]
            assert counts["new_con"] == 1
            assert counts["bind_att"] == 1
            # Pure attached query must NOT falsely depend on local `vendors`.
            assert first_results[0][2] == ()
            assert first_results[2][2] == ("beat",)
            assert first_results[5][2] == ("vendors",)

            # Repeating every query hits _dep_cache with zero extra connections, attaches, or probes.
            probes_after_first = counts["probes"]
            second_results = [extract_sql_dependencies(b.core, rev, sql, project=proj) for sql, proj in queries]
            assert second_results == first_results
            assert counts["new_con"] == 1
            assert counts["bind_att"] == 1
            assert counts["probes"] == probes_after_first

            # Verify 100% exact equality against the uncached fresh-connection path.
            monkeypatch.setattr(attach, "bind_attached", orig_bind)
            for (sql, proj), got in zip(queries, first_results, strict=True):
                assert got == _uncached_extract(b.core, rev, sql, project=proj)
            monkeypatch.setattr(attach, "bind_attached", _count_bind)

        # Updating a local table invalidates affected cached queries without reopening dep_con or re-binding attachments.
        b.drop("beat")
        b.add_table("beat", [{"id": 1, "vendor": "Acme", "extra": "ok"}], key="id")
        with b.core._read_rev() as rev:
            r_local = extract_sql_dependencies(b.core, rev, "SELECT * FROM beat")
            assert "extra" in dict(r_local[4])
            assert counts["new_con"] == 1
            assert counts["bind_att"] == 1


def test_attached_dep_cache_invalidates_on_repin_detach_reattach_and_restore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Edition re-pin, detach, re-attach, and snapshot restore cleanly invalidate dep_con and _dep_cache."""
    monkeypatch.setenv("LACELEAF_REMOTE_CACHE", str(tmp_path / "rcache"))
    desk_path = tmp_path / "desk"
    remote_dir = tmp_path / "remote"
    url = remote_dir.as_uri()
    _publish_vendors(desk_path, remote_dir, [{"id": 1, "vendor": "Acme", "amount": 100}])

    with laceleaf.open(tmp_path / "beat", create=True) as b:
        b.add_table("beat", [{"id": 1, "vendor": "Acme"}], key="id")
        b.attach("docs", url)
        b.snapshot("pinned_v1")

        sql_att = "SELECT * FROM docs.vendors"
        with b.core._read_rev() as rev:
            r_v1 = extract_sql_dependencies(b.core, rev, sql_att)
            assert r_v1 == _uncached_extract(b.core, rev, sql_att)
            assert "note" not in dict(r_v1[4])

        # Re-pin to v2 with an added column: cache and dep_con must invalidate.
        _publish_vendors(desk_path, remote_dir, [{"id": 1, "vendor": "Acme", "amount": 100, "note": "updated"}])
        b.attach("docs", url)
        with b.core._read_rev() as rev:
            r_v2 = extract_sql_dependencies(b.core, rev, sql_att)
            assert r_v2 == _uncached_extract(b.core, rev, sql_att)
            assert "note" in dict(r_v2[4])

        # Detach `docs` from the attachments registry: attached SQL must fail; local SQL still works.
        with b.core.catalog.write() as tx:
            att_desc = tx.relations[attach.ATTACHMENTS_REGISTRY_NAME]
            tx.set_relation(replace(att_desc, meta={**att_desc.meta, "attachments": {}}))
        with b.core._read_rev() as rev:
            with pytest.raises(LaceleafError) as exc:
                extract_sql_dependencies(b.core, rev, sql_att)
            assert exc.value.code == "invalid_sql"
            assert extract_sql_dependencies(b.core, rev, "SELECT * FROM beat") == _uncached_extract(
                b.core, rev, "SELECT * FROM beat"
            )

        # Re-attach `docs` -> v2: attached SQL works again and matches uncached.
        b.attach("docs", url)
        with b.core._read_rev() as rev:
            r_reatt = extract_sql_dependencies(b.core, rev, sql_att)
            assert r_reatt == _uncached_extract(b.core, rev, sql_att)
            assert "note" in dict(r_reatt[4])

        # Restore snapshot `pinned_v1`: reverts to v1 schema without `note`.
        b.restore("pinned_v1")
        with b.core._read_rev() as rev:
            r_restored = extract_sql_dependencies(b.core, rev, sql_att)
            assert r_restored == _uncached_extract(b.core, rev, sql_att)
            assert "note" not in dict(r_restored[4])


def test_attached_dep_cache_offline_and_online_transitions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Offline attachments never poison dep_con or _dep_cache, and coming back online restores warm caching."""
    monkeypatch.setenv("LACELEAF_REMOTE_CACHE", str(tmp_path / "rcache"))
    remote_dir = tmp_path / "remote"
    gone_dir = tmp_path / "remote_gone"
    url = remote_dir.as_uri()
    _publish_vendors(tmp_path / "desk", remote_dir, [{"id": 1, "vendor": "Acme", "amount": 100}])

    beat_path = tmp_path / "beat"
    with laceleaf.open(beat_path, create=True) as b:
        b.add_table("beat", [{"id": 1, "vendor": "Acme"}], key="id")
        b.attach("docs", url)

    # Take remote offline and switch to a cold cache before reopening.
    shutil.move(remote_dir, gone_dir)
    monkeypatch.setenv("LACELEAF_REMOTE_CACHE", str(tmp_path / "cold_cache"))

    with laceleaf.open(beat_path) as b:
        with b.core._read_rev() as rev:
            # First probe sees offline attachment during bind_attached: local SQL succeeds, but nothing is cached.
            r_local = extract_sql_dependencies(b.core, rev, "SELECT * FROM beat")
            assert r_local[2] == ("beat",)
            assert "docs" in attach._state(b.core).errors
            assert b.core._dep_box[0] is None
            assert len(b.core._dep_cache) == 0

            # Attached SQL fails cleanly while offline.
            with pytest.raises(LaceleafError) as exc:
                extract_sql_dependencies(b.core, rev, "SELECT * FROM docs.vendors")
            assert exc.value.code == "invalid_sql"
            with pytest.raises(LaceleafError) as ex_err:
                attach.explain(b.core, "SELECT * FROM docs.vendors")
            assert ex_err.value.code == "unreachable"

        # Bring remote back online: fresh fallback clears st.errors, then subsequent calls resume warm caching.
        shutil.move(gone_dir, remote_dir)
        with b.core._read_rev() as rev:
            r_recovered = extract_sql_dependencies(b.core, rev, "SELECT * FROM docs.vendors")
            assert r_recovered == _uncached_extract(b.core, rev, "SELECT * FROM docs.vendors")
            assert "docs" not in attach._state(b.core).errors

            # Next call warms dep_con and caches; third call hits _dep_cache with 0 new_dep_con calls.
            new_cons = {"n": 0}
            orig_new = core_dep_cache.new_dep_con

            def _count_new(*args: Any, **kwargs: Any) -> Any:
                new_cons["n"] += 1
                return orig_new(*args, **kwargs)

            monkeypatch.setattr(core_dep_cache, "new_dep_con", _count_new)
            monkeypatch.setattr(laceleaf.core.engine, "new_dep_con", _count_new)
            assert extract_sql_dependencies(b.core, rev, "SELECT * FROM docs.vendors") == r_recovered
            assert new_cons["n"] == 1
            assert b.core._dep_box[0] is not None
            assert extract_sql_dependencies(b.core, rev, "SELECT * FROM docs.vendors") == r_recovered
            assert new_cons["n"] == 1

            # If another code path records an attach error on the warm handle, dep_con and _dep_cache invalidate cleanly.
            attach._state(b.core).errors["docs"] = ("unreachable", "simulated offline")
            r_local2 = extract_sql_dependencies(b.core, rev, "SELECT * FROM beat")
            assert r_local2[2] == ("beat",)
            assert "docs" not in attach._state(b.core).errors  # fresh bind_attached healed it
            assert b.core._dep_box[0] is None
            assert len(b.core._dep_cache) == 0


def test_warm_dependency_probe_only_materializes_referenced_tables(tmp_path: Path) -> None:
    root = tmp_path / "lazy"
    cat = SQLiteCatalog(root)
    core = Core(cat, root)
    try:
        for name in ("items", "other"):
            core.write_keyed(name, [{"id": 1}], keys=["id"])
        with cat.read() as rev:
            assert extract_sql_dependencies(core, rev, "SELECT count(*) FROM items")[2] == ("items",)
            assert "other" not in core._dep_stubs
            assert extract_sql_dependencies(core, rev, "SELECT id FROM other")[2] == ("other",)
    finally:
        core.close()
