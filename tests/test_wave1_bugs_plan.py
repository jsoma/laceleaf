"""Regression tests for Wave 1 plan bugs:
- Bug 8a: `_laceleaf.rk_{id(spec)}_{i}` scratch-table leak on warm/pooled DuckDB connections.
- Bug 8b: `b.plan()` executing `plan_sql(spec)` multiple times (up to 3x) instead of once.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

import laceleaf
import laceleaf.core.pool as pool_mod
import laceleaf.pipeline.plan as plan_mod
import laceleaf.pipeline.run as run_mod


def _rk_tables_on_con(con: Any) -> list[str]:
    rows = con.execute(
        "SELECT table_name FROM duckdb_tables() "
        "WHERE NOT internal AND NOT temporary AND database_name = current_database() "
        "AND schema_name = '_laceleaf' AND starts_with(table_name, 'rk_')"
    ).fetchall()
    return [str(name) for (name,) in rows]


def _rk_tables_across_bucket(b: laceleaf.Bucket) -> list[str]:
    """Return every `_laceleaf.rk_*` scratch table still present on `b`'s warm or idle DuckDB connections."""
    seen: set[int] = set()
    conns: list[Any] = []
    if b._warm_conn is not None and b._warm_conn.con is not None:
        seen.add(id(b._warm_conn.con))
        conns.append(b._warm_conn.con)
    for entry in b.core._idle_binds:
        if entry.con is not None and id(entry.con) not in seen:
            seen.add(id(entry.con))
            conns.append(entry.con)
    leaked: list[str] = []
    for con in conns:
        leaked.extend(_rk_tables_on_con(con))
    return leaked


def _setup_keyed_bucket(tmp_path: Path) -> laceleaf.Bucket:
    b = laceleaf.open(tmp_path / "b", create=True)
    b.add_table(
        "payments",
        [
            {"id": "P1", "dept": "D1", "vendor": "V1", "amount": 100},
            {"id": "P2", "dept": "D2", "vendor": "V2", "amount": 200},
            {"id": "P3", "dept": "D1", "vendor": "V1", "amount": 300},
        ],
        key="id",
    )
    b.add_table(
        "contracts",
        [
            {"id": "C1", "agency": "D1", "title": "Alpha"},
            {"id": "C2", "agency": "D2", "title": "Beta"},
        ],
        key="id",
    )
    b.add_table(
        "vendors",
        [
            {"id": "V1", "code": "V1", "name": "Acme"},
            {"id": "V2", "code": "V2", "name": "Globex"},
        ],
        key="id",
    )
    return b


def _spy_plan_sql(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Count every `plan_sql(spec)` call made through either `laceleaf.pipeline.plan` or `laceleaf.pipeline.run`."""
    calls: list[str] = []
    orig = plan_mod.plan_sql

    def wrapped(spec: Any) -> str:
        sql = orig(spec)
        calls.append(sql)
        return sql

    monkeypatch.setattr(plan_mod, "plan_sql", wrapped)
    monkeypatch.setattr(run_mod, "plan_sql", wrapped)
    return calls


def _spy_pool_cleanup_rk(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record any `_laceleaf.rk_*` scratch tables that `close_spec()` failed to drop before returning the connection."""
    missed: list[str] = []
    orig = pool_mod._cleanup_scratch

    def wrapped(con: Any, entry: Any, *, reset_search_path: bool) -> bool:
        missed.extend(_rk_tables_on_con(con))
        return orig(con, entry, reset_search_path=reset_search_path)

    monkeypatch.setattr(pool_mod, "_cleanup_scratch", wrapped)
    return missed


# ---- Bug 8a: `_laceleaf.rk_*` scratch-table cleanup ----------------------------------------------------------------


def test_keyed_reference_plan_and_run_drop_rk_scratch_tables_on_warm_conns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Planning and running with keyed references over a held filtered Relation must track
    and drop every `_laceleaf.rk_*` scratch table in `close_spec()` before releasing the connection."""
    b = _setup_keyed_bucket(tmp_path)
    try:
        @laceleaf.tool(columns={"matched": str})
        def check_refs(row: laceleaf.Row) -> dict[str, Any]:
            c_ids = ",".join(str(r["id"]) for r in row.reference_rows("contracts"))
            v_ids = ",".join(str(r["name"]) for r in row.reference_rows("vendors"))
            return {"matched": f"{c_ids}|{v_ids}"}

        refs = {"contracts": ("dept", "agency"), "vendors": ("vendor", "code")}
        # Filtering produces a held Relation on `b._warm_conn`, so `spec.source.con is not spec.con`,
        # taking the `_laceleaf.rk_{id(spec)}_{i}` materialization path in `_keyed_ref_sigs`.
        rel = b["payments"].filter("amount >= 100")
        missed_by_close_spec = _spy_pool_cleanup_rk(monkeypatch)

        # 1. Saved plan
        p1 = rel.plan(check_refs, into="checked", reference=refs)
        assert p1.to_run == 3
        assert missed_by_close_spec == []
        assert _rk_tables_across_bucket(b) == []

        # 2. Repeated saved plan on warm connections
        p2 = rel.plan(check_refs, into="checked", reference=refs)
        assert p2.to_run == 3
        assert missed_by_close_spec == []
        assert _rk_tables_across_bucket(b) == []

        # 3. Saved run
        out = rel.run(check_refs, into="checked", reference=refs, strict=True)
        assert out.summary.processed == 3 and out.summary.failed == 0
        assert missed_by_close_spec == []
        assert _rk_tables_across_bucket(b) == []

        # 4. Unsaved preview plan & run
        p_unsaved = rel.plan(check_refs, reference=refs)
        assert p_unsaved.reused == 3 and p_unsaved.to_run == 0
        assert missed_by_close_spec == []
        assert _rk_tables_across_bucket(b) == []

        prev = rel.run(check_refs, reference=refs, reuse=False, strict=True)
        assert prev.processed == 3
        assert missed_by_close_spec == []
        assert _rk_tables_across_bucket(b) == []
    finally:
        b.close()


def test_keyed_reference_close_spec_drops_rk_tables_on_retained_warm_conn(tmp_path: Path) -> None:
    """Even when the underlying DuckDB connection stays open (not swept by pool checkin),
    `close_spec(spec)` itself must drop every `_laceleaf.rk_*` table created during planning."""
    b = _setup_keyed_bucket(tmp_path)
    try:
        @laceleaf.tool(columns={"matched": str})
        def check_refs(row: laceleaf.Row) -> dict[str, Any]:
            return {"matched": str(row["id"])}

        refs = {"contracts": ("dept", "agency"), "vendors": ("vendor", "code")}
        rel = b["payments"].filter("amount >= 100")
        assert b._warm_conn is not None and b._warm_conn.con is not None
        warm_con = b._warm_conn.con

        spec = plan_mod.build_spec(
            b,
            check_refs,
            plan_mod.RunOptions(over=rel, into="checked", reference=refs),
        )
        assert spec.pin is not None and spec.pin._bound is not None
        rk_before_release: list[str] = []
        bound = spec.pin._bound
        orig_release = bound._state[3]
        assert orig_release is not None
        spec_con = spec.con

        def inspect_before_release(con: Any) -> None:
            rk_before_release.extend(_rk_tables_on_con(con))
            orig_release(con)

        bound._state[3] = inspect_before_release
        try:
            plan_mod.select_units(spec)
            plan_mod.check_layer(spec)
            plan_mod.plan_sql(spec)
            # Confirm `_laceleaf.rk_*` tables were indeed materialized on `spec.con`.
            assert len(_rk_tables_on_con(spec_con)) == 2
        finally:
            plan_mod.close_spec(spec)

        assert rk_before_release == []
        assert _rk_tables_on_con(warm_con) == []
        assert _rk_tables_across_bucket(b) == []
    finally:
        b.close()


def test_keyed_reference_partial_creation_error_cleans_up_rk_scratch_tables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If an error occurs partway through `_keyed_ref_sigs` (after creating `_laceleaf.rk_*_0`,
    before finishing `_laceleaf.rk_*_1`), `close_spec()` still drops the already-created scratch table."""
    b = _setup_keyed_bucket(tmp_path)
    try:
        @laceleaf.tool(columns={"matched": str})
        def check_refs(row: laceleaf.Row) -> dict[str, Any]:
            return {"matched": str(row["id"])}

        refs = {"contracts": ("dept", "agency"), "vendors": ("vendor", "code")}
        rel = b["payments"].filter("amount >= 100")
        missed_by_close_spec = _spy_pool_cleanup_rk(monkeypatch)

        orig_fp = plan_mod.keyed_ref_fingerprints_sql
        seen = 0

        def fail_on_second(ref_sql: str, right_col: str) -> str:
            nonlocal seen
            seen += 1
            if seen == 2:
                raise RuntimeError("injected failure on second keyed reference")
            return orig_fp(ref_sql, right_col)

        monkeypatch.setattr(plan_mod, "keyed_ref_fingerprints_sql", fail_on_second)
        with pytest.raises(RuntimeError, match="injected failure on second keyed reference"):
            rel.plan(check_refs, into="checked", reference=refs)

        assert missed_by_close_spec == []
        assert _rk_tables_across_bucket(b) == []
    finally:
        b.close()


# ---- Bug 8b: `b.plan()` deduplicates `plan_sql(spec)` execution ------------------------------------------------


def test_plan_executes_plan_sql_once_across_plain_limited_scoped_and_cached_plans(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`b.plan()` must invoke `plan_sql(spec)` once across plain, limited, scoped, and preview-cached plans."""
    b = _setup_keyed_bucket(tmp_path)
    try:
        b.save_view("high_payments", "SELECT * FROM payments WHERE amount >= 100")

        @laceleaf.tool(columns={"tag": str})
        def plain_tagger(row: laceleaf.Row) -> dict[str, Any]:
            return {"tag": f"p:{row['id']}"}

        # 1. Plain table plan (empty session cache, no scope)
        calls = _spy_plan_sql(monkeypatch)
        p_plain = b["payments"].plan(plain_tagger, into="plain_out")
        assert len(calls) == 1
        assert p_plain.to_run == 3 and p_plain.reused == 0 and p_plain.reused_from_preview == 0
        assert p_plain.run_refs == frozenset()
        assert "3 rows from payments" in p_plain.grain

        # 2. Limited relation plan
        calls.clear()
        p_lim = b["payments"].order("id").limit(2).plan(plain_tagger, into="lim_out")
        assert len(calls) == 1
        assert p_lim.to_run == 2 and p_lim.reused == 0 and p_lim.run_refs == frozenset()

        # 3. Scoped saved-view plan (`spec.scope is not None`) with empty session cache
        expected_refs = frozenset(str(r[0]) for r in b.sql("SELECT unit_ref FROM high_payments").fetchall())
        assert len(expected_refs) == 3
        calls.clear()
        p_view = b["high_payments"].plan(plain_tagger, into="view_out")
        assert len(calls) == 1
        assert p_view.to_run == 3 and p_view.reused == 0 and p_view.run_refs == expected_refs

        # 4. Scoped saved-view plan WITH preview session cache populated (previously called plan_sql 3x!)
        prev = b["payments"].order("id").limit(2).run(plain_tagger, strict=True)
        assert prev.processed == 2
        calls.clear()
        p_view_cached = b["high_payments"].plan(plain_tagger, into="view_out")
        assert len(calls) == 1
        assert p_view_cached.to_run == 1 and p_view_cached.reused == 2 and p_view_cached.reused_from_preview == 2
        assert p_view_cached.run_refs == expected_refs

        # 5. Scoped plan with reuse=False ignores session cache and still calls plan_sql once
        calls.clear()
        p_view_forced = b["high_payments"].plan(plain_tagger, into="view_out", reuse=False)
        assert len(calls) == 1
        assert p_view_forced.to_run == 3 and p_view_forced.reused == 0 and p_view_forced.reused_from_preview == 0
        assert p_view_forced.run_refs == expected_refs
    finally:
        b.close()


def test_plan_executes_plan_sql_once_for_keyed_reference_initial_rerun_and_reused_plans(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Scoped keyed-reference plans run `plan_sql(spec)` once on initial plan, reference-change rerun, and full reuse."""
    b = _setup_keyed_bucket(tmp_path)
    try:
        b.save_view("high_payments", "SELECT * FROM payments WHERE amount >= 100")

        @laceleaf.tool(columns={"tag": str})
        def tagger(row: laceleaf.Row) -> dict[str, Any]:
            c_ids = ",".join(str(r["id"]) for r in row.reference_rows("contracts"))
            return {"tag": f"{row['id']}:{c_ids}"}

        expected_refs = frozenset(str(r[0]) for r in b.sql("SELECT unit_ref FROM high_payments").fetchall())
        refs = {"contracts": ("dept", "agency")}
        calls = _spy_plan_sql(monkeypatch)

        p_keyed = b["high_payments"].plan(tagger, into="keyed_out", reference=refs)
        assert len(calls) == 1
        assert p_keyed.to_run == 3 and p_keyed.reused == 0 and p_keyed.run_refs == expected_refs
        assert _rk_tables_across_bucket(b) == []

        b["high_payments"].run(tagger, into="keyed_out", reference=refs, strict=True)
        assert _rk_tables_across_bucket(b) == []

        # Mutate contract C1 (agency D1, matched by P1 and P3) -> 2 reruns, 1 reused, 1 plan_sql call
        b.add_table(
            "contracts",
            [{"id": "C1", "agency": "D1", "title": "Alpha v2"}],
            key="id",
            mode="append",
        )
        d1_refs = frozenset(
            str(r[0]) for r in b.sql("SELECT unit_ref FROM high_payments WHERE dept = 'D1'").fetchall()
        )
        assert len(d1_refs) == 2
        calls.clear()
        p_rerun = b["high_payments"].plan(tagger, into="keyed_out", reference=refs)
        assert len(calls) == 1
        assert p_rerun.to_run == 2 and p_rerun.reused == 1
        assert p_rerun.rerun == {"reference changed": 2}
        assert p_rerun.run_refs == d1_refs
        assert _rk_tables_across_bucket(b) == []

        # After running those 2 reruns, follow-up plan has 0 to run, 3 reused, empty run_refs, 1 plan_sql call
        b["high_payments"].run(tagger, into="keyed_out", reference=refs, strict=True)
        calls.clear()
        p_done = b["high_payments"].plan(tagger, into="keyed_out", reference=refs)
        assert len(calls) == 1
        assert p_done.to_run == 0 and p_done.reused == 3 and p_done.run_refs == frozenset()
        assert _rk_tables_across_bucket(b) == []
    finally:
        b.close()


def test_plan_single_pass_preserves_waiting_and_tool_changed_notices_with_scope_and_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Single-pass planning preserves `waiting` counts/notices and `tool changed` code notices
    even when `spec.scope` is set and `_session_cache` is populated."""
    b = _setup_keyed_bucket(tmp_path)
    try:
        b.save_view("high_payments", "SELECT * FROM payments WHERE amount >= 100")

        @laceleaf.tool(columns={"stage1": str})
        def s1(row: laceleaf.Row) -> dict[str, Any]:
            return {"stage1": f"s1:{row['id']}"}

        # Populate stage1 only for P1 (leaving P2 and P3 waiting for downstream stage2).
        b["payments"].filter("id = 'P1'").run(s1, into="layer1", strict=True)

        @laceleaf.tool(columns={"stage2": str})
        def s2(row: laceleaf.Row) -> dict[str, Any]:
            return {"stage2": f"v1:{row['id']}"}

        # Run stage2 for P1 into layer2, then run a preview of a new version to populate session cache.
        b["high_payments"].run(s2, into="layer2", using="layer1", strict=True)

        @laceleaf.tool(columns={"stage2": str}, name="s2")
        def s2_v2(row: laceleaf.Row) -> dict[str, Any]:
            return {"stage2": f"v2:{row['id']}"}

        # Warm session cache with an unrelated preview so `need_session` is True alongside `need_run_refs`.
        b["payments"].limit(1).run(s1, strict=True)

        calls = _spy_plan_sql(monkeypatch)
        p = b["high_payments"].plan(s2_v2, into="layer2", using="layer1")
        assert len(calls) == 1
        assert p.to_run == 1
        assert p.waiting == 2
        assert p.reused == 0
        assert p.rerun == {"tool changed": 1}
        assert len(p.run_refs) == 1
        assert any("waiting:" in n for n in p.notices)
        assert any("s2" in n and "changed" in n for n in p.notices)
    finally:
        b.close()


def test_count_plan_optional_run_items_aggregate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`count_plan` defaults to empty `run_items` and collects `(unit_ref, using_sig, source_sig)` when requested."""
    b = _setup_keyed_bucket(tmp_path)
    try:
        @laceleaf.tool(columns={"tag": str})
        def tagger(row: laceleaf.Row) -> dict[str, Any]:
            return {"tag": str(row["id"])}

        b["payments"].filter("id = 'P1'").run(tagger, into="tagged", strict=True)
        calls = _spy_plan_sql(monkeypatch)
        spec = plan_mod.build_spec(b, tagger, plan_mod.RunOptions(over="payments", into="tagged"))
        try:
            plan_mod.select_units(spec)
            plan_mod.check_layer(spec)

            default_counts = plan_mod.count_plan(spec)
            assert len(calls) == 1
            assert default_counts["run"] == 2 and default_counts["reuse"] == 1
            assert default_counts["run_items"] == []

            calls.clear()
            with_items = plan_mod.count_plan(spec, include_run_items=True)
            assert len(calls) == 1
            assert with_items["run"] == 2 and with_items["reuse"] == 1
            expected_refs = {
                str(r[0]) for r in b.sql("SELECT unit_ref FROM payments WHERE id IN ('P2', 'P3')").fetchall()
            }
            assert {u for u, _, _ in with_items["run_items"]} == expected_refs
            assert all(u_sig == "" and s_sig == "plain" for _, u_sig, s_sig in with_items["run_items"])
        finally:
            plan_mod.close_spec(spec)
    finally:
        b.close()
