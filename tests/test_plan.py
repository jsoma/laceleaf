"""direct-run planning: selection binding and pinning, plan counts and reasons, scoped removal (no runner)."""
from __future__ import annotations

from dataclasses import replace

import pyarrow as pa
import pytest

import laceleaf
from laceleaf.pipeline import scopes
from laceleaf.pipeline.plan import (
    RunOptions,
    build_spec,
    check_layer,
    close_spec,
    count_plan,
    describe_grain,
    pin,
    select,
    select_units,
)
from laceleaf.storage.catalog import RelationDescriptor
from laceleaf.storage.handles import _meta


def tag(row):
    return {"tag": row["t"].upper()}


@pytest.fixture
def b(tmp_path):
    bucket = laceleaf.open(tmp_path / "b", create=True)
    bucket.add_table("items", [{"id": 1, "t": "a"}, {"id": 2, "t": "b"}, {"id": 3, "t": "c"}], key="id")
    yield bucket
    bucket.close()


def spec_for(b, over, **kw):
    spec = build_spec(b, tag, RunOptions(over=over, columns={"tag": str}, **kw))
    select_units(spec)
    return spec


def refs(spec):
    return sorted(r[0] for r in spec.con.execute(spec.sel_sql).fetchall())


def make_layer(b, name, meta):
    with b.core.transaction() as tx:
        tx.set_relation(RelationDescriptor(name=name, schema=(("input_unit_ref", "VARCHAR"), ("tag", "VARCHAR")),
                                           policy="derived", parts=(), meta=meta))


def test_build_spec_binds_a_name_sql_and_a_relation_with_keys_and_deps(b):
    whole = spec_for(b, "items", into="tagged")
    assert refs(whole) == ["items:1.0", "items:2.0", "items:3.0"] and whole.homes == ["items"]
    assert whole.source.name == "items" and whole.source.deps == ("items",)
    assert whole.source.descriptor is whole.relations["items"]
    assert whole.source.keys == (("id", "BIGINT"),)
    assert whole.scope is None   # a table is not a durable selection
    sql = spec_for(b, "SELECT * FROM items WHERE id > 1", into="tagged")
    assert refs(sql) == ["items:2.0", "items:3.0"] and sql.source.deps == ("items",)
    assert sql.source.keys == (("id", "BIGINT"),)
    rel = spec_for(b, b["items"].filter("id = 2"), into="tagged")
    assert refs(rel) == ["items:2.0"] and rel.source.deps == ("items",)   # original inputs, not the scratch table
    assert rel.homes == ["items"] and rel.source.keys == (("id", "BIGINT"),)
    assert describe_grain(rel) == "1 row from items"
    for spec in (whole, sql, rel):
        close_spec(spec)


def test_a_held_relation_is_read_at_its_own_revision_and_never_replayed(b):
    held = b.sql("SELECT * FROM items WHERE id <= 2")
    b.add_table("items", [{"id": 0, "t": "z"}], key="id")   # would match the SQL if it were run again now
    spec = spec_for(b, held, into="tagged")
    assert refs(spec) == ["items:1.0", "items:2.0"]
    assert spec.source.revision < spec.pin.revision and spec.source.deps == ("items",)
    assert spec.source.handle is _meta(held).rev_handle and spec.source.rev is spec.source.handle.rev
    assert spec.source.rev.revision == spec.source.revision and spec.source.con is not spec.con
    fresh = spec_for(b, "SELECT * FROM items WHERE id <= 2", into="tagged")   # a fresh call sees the new row
    assert len(refs(fresh)) == 3 and set(refs(spec)) < set(refs(fresh))
    close_spec(spec)
    close_spec(fresh)


def test_a_held_relation_over_an_edited_row_is_refused_as_not_current(b):
    held = b.sql("SELECT * FROM items")
    b.add_table("items", [{"id": 1, "t": "edited"}], key="id")
    with pytest.raises(laceleaf.LaceleafError) as exc:
        spec_for(b, held, into="tagged")
    assert exc.value.code == "gone"


def test_bad_selections_are_refused(b):
    for over, code in (("SELECT id FROM items", "no_unit_ref"), ("SELECT * FROM nowhere", "invalid_sql"),
                       ("nowhere", "unknown_name"), ("DELETE FROM items", "read_only")):
        with pytest.raises(laceleaf.LaceleafError) as exc:
            spec_for(b, over, into="tagged")
        assert exc.value.code == code, over


def test_plan_counts_a_first_run_then_reuse_and_rerun_reasons_from_layer_status(b):
    spec = spec_for(b, "items", into="tagged")
    check_layer(spec)
    counts = count_plan(spec)
    assert (counts["run"], counts["reuse"], counts["rerun"]) == (3, 0, {})
    tool, recipe_sig, run_sig = spec.tool, spec.recipe_sig, spec.run_sig
    close_spec(spec)

    def row(ref, fn, recipe=recipe_sig):
        return (f"SELECT '{ref}' AS unit_ref, 'done' AS state, '{tool.name}' AS made_by, 1::BIGINT AS live, "
                f"1::BIGINT AS seq, '{fn}' AS fn, '{recipe}' AS recipe_sig, '{run_sig}' AS run_sig, '' AS using_sig")

    make_layer(b, "tagged", {"sources": ["items"]})
    b.save_view("tagged_status", " UNION ALL ".join([
        row("items:1.0", tool.code), row("items:2.0", "old-code"), row("items:3.0", tool.code, "old-settings")]))
    spec = spec_for(b, "items", into="tagged")
    check_layer(spec)
    counts = count_plan(spec)
    assert (counts["run"], counts["reuse"]) == (2, 1)
    assert counts["rerun"] == {"tool changed": 1, "settings changed": 1}
    close_spec(spec)
    b.add_table("items", [{"id": 1, "t": "edited"}], key="id")   # a new version of a reused unit
    spec = spec_for(b, "items", into="tagged")
    check_layer(spec)
    assert count_plan(spec)["rerun"] == {"tool changed": 1, "settings changed": 1, "input changed": 1}
    close_spec(spec)


def test_check_layer_refuses_a_non_layer_target_and_a_layer_built_from_itself(b):
    spec = spec_for(b, "items", into="items")
    with pytest.raises(laceleaf.LaceleafError) as exc:
        check_layer(spec)
    assert exc.value.code == "name_collision"
    close_spec(spec)
    make_layer(b, "tagged", {})
    b.save_view("loop", "SELECT unit_ref FROM tagged")
    spec = spec_for(b, "SELECT * FROM items WHERE unit_ref IN (SELECT unit_ref FROM loop)", into="tagged")
    with pytest.raises(laceleaf.LaceleafError, match="built from itself"):
        check_layer(spec)
    close_spec(spec)


def test_a_saved_view_run_owns_one_scope_across_redefinitions(b):
    b.save_view("chosen", "SELECT * FROM items")
    first = spec_for(b, "chosen", into="tagged")
    key = first.scope[0]
    assert key.startswith("sql:")
    close_spec(first)
    b.save_view("chosen", "SELECT * FROM items WHERE id = 1")
    second = spec_for(b, "chosen", into="tagged")
    assert second.scope[0] == key and refs(second) == ["items:1.0"]
    close_spec(second)


def _seed_scopes(b, into: str, owners: dict[str, tuple[list[str], str | None]]) -> None:
    meta_scopes = {owner: {"sql": live_sql} for owner, (_, live_sql) in owners.items()}
    rows = [
        (scopes.KIND_LAYER, owner, entity, False)
        for owner, (entities, _) in owners.items()
        for entity in entities
    ]
    delta = pa.table(
        {
            "scope_kind": pa.array([r[0] for r in rows], type=pa.string()),
            "owner": pa.array([r[1] for r in rows], type=pa.string()),
            "entity": pa.array([r[2] for r in rows], type=pa.string()),
            "_laceleaf_deleted": pa.array([r[3] for r in rows], type=pa.bool_()),
        }
    )
    with b.core.transaction() as tx:
        desc = tx.relations[into]
        tx.set_relation(replace(desc, meta={**desc.meta, "scopes": meta_scopes}))
        scopes.write_delta_tx(b.core, tx, into, delta, ensure_table=True)


def _layer_scope_entities(b, into: str) -> dict[str, list[str]]:
    rows = b.core.query_rows(
        f'SELECT owner, entity FROM main."_scopes__{into}" '
        f"WHERE scope_kind = 'layer' ORDER BY owner, entity"
    )
    out: dict[str, list[str]] = {}
    for row in rows:
        out.setdefault(str(row["owner"]), []).append(str(row["entity"]))
    return out


def test_scoped_removal_counts_only_units_no_other_owner_holds(b):
    make_layer(b, "tagged", {})
    _seed_scopes(b, "tagged", {
        "ns:a": (["items:1", "items:2", "items:3"], None),
        "ns:b": (["items:3"], None),
    })
    a = spec_for(b, "SELECT * FROM items WHERE id = 1", into="tagged", scope=("ns:a", "SELECT 1"))
    assert scopes.removed(a) == 1   # items:3 stays: ns:b still holds it
    assert [r[0] for r in a.con.execute(scopes.removed_sql(a)).fetchall()] == ["items:2"]
    delta = scopes.prepare_layer_update(a, a.layer("tagged"))
    assert delta is not None
    assert delta.meta_scopes == {"ns:a": {"sql": "SELECT 1"}, "ns:b": {"sql": None}}
    with b.core.transaction() as tx:
        tx.set_relation(replace(tx.relations["tagged"], meta={**tx.relations["tagged"].meta, "scopes": delta.meta_scopes}))
        scopes.write_delta_tx(b.core, tx, "tagged", delta.delta_table, ensure_table=delta.ensure_table)
    close_spec(a)
    assert _layer_scope_entities(b, "tagged") == {"ns:a": ["items:1"], "ns:b": ["items:3"]}
    again = spec_for(b, "SELECT * FROM items WHERE id = 1", into="tagged", scope=("ns:a", "SELECT 1"))
    assert scopes.removed(again) == 0 and scopes.prepare_layer_update(again, again.layer("tagged")) is None
    close_spec(again)
    sibling = spec_for(b, "items", into="tagged", scope=("ns:b", None))
    assert scopes.removed(sibling) == 0
    close_spec(sibling)


def test_an_unscoped_layer_records_nothing_and_an_adhoc_run_keeps_what_it_made(b):
    make_layer(b, "tagged", {})
    spec = spec_for(b, "items", into="tagged")
    assert scopes.removed(spec) == 0 and scopes.prepare_layer_update(spec, spec.layer("tagged")) is None
    close_spec(spec)
    _seed_scopes(b, "tagged", {"sql:x": (["items:2"], None)})
    adhoc = spec_for(b, "SELECT * FROM items WHERE id = 1", into="tagged")
    delta = scopes.prepare_layer_update(adhoc, adhoc.layer("tagged"))
    assert delta is not None
    assert delta.meta_scopes == {"sql:x": {"sql": None}, "adhoc": {"sql": None}}
    with b.core.transaction() as tx:
        tx.set_relation(replace(tx.relations["tagged"], meta={**tx.relations["tagged"].meta, "scopes": delta.meta_scopes}))
        scopes.write_delta_tx(b.core, tx, "tagged", delta.delta_table, ensure_table=delta.ensure_table)
    close_spec(adhoc)
    assert _layer_scope_entities(b, "tagged") == {"adhoc": ["items:1"], "sql:x": ["items:2"]}


def test_typed_source_keys_survive_an_empty_held_selection(tmp_path):
    csv_path = tmp_path / "schedule.csv"
    csv_path.write_text("slot,label\n09:30:00,morning\n14:15:00,afternoon\n", encoding="utf-8")
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("schedule", csv_path, key="slot")
        for over, n in ((b["schedule"], 2), (b["schedule"].filter("false"), 0)):
            spec = spec_for(b, over, into="tagged")
            assert spec.source.keys == (("slot", "TIME"),) and len(refs(spec)) == n
            check_layer(spec)
            assert count_plan(spec)["run"] == n
            close_spec(spec)


def test_pages_of_a_file_collection_select_with_file_unit_keys(tmp_path):
    from conftest import make_pdf

    make_pdf(tmp_path / "a.pdf", 2)
    make_pdf(tmp_path / "b.pdf", 1)
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_files("pdfs", [tmp_path / "a.pdf", tmp_path / "b.pdf"])
        spec = spec_for(b, b.pages("pdfs"), into="ocr")
        check_layer(spec)
        assert spec.homes == ["pdfs"] and spec.source.deps == ("pdfs",)
        assert spec.source.keys == (("file", "VARCHAR"), ("page", "BIGINT"))
        assert spec.source_keys == [["file", "VARCHAR"], ["page", "BIGINT"]]
        assert describe_grain(spec) == "3 pages from 2 pdfs"
        close_spec(spec)
        whole = spec_for(b, "pdfs", into="seen")
        assert whole.source.keys == (("file", "VARCHAR"),) and describe_grain(whole) == "2 pdfs"
        close_spec(whole)


def test_a_relation_from_another_bucket_is_refused(tmp_path):
    with laceleaf.open(tmp_path / "a", create=True) as a, laceleaf.open(tmp_path / "b", create=True) as b:
        a.add_table("items", [{"key": "other"}], key="key")
        b.add_table("items", [{"key": "mine"}], key="key")
        with pytest.raises(laceleaf.LaceleafError) as exc:
            b.plan(lambda row: {"x": 1}, over=a["items"], columns={"x": int})
        assert exc.value.code == "invalid_argument"
        at = pin(b)
        try:
            with pytest.raises(laceleaf.LaceleafError):
                select(b, a["items"], at=at)
            same = select(b, b["items"], at=at)
            try:
                assert same.con.execute(f"SELECT count(*) FROM ({same.sql})").fetchone() == (1,)
            finally:
                same.close()
        finally:
            at.close()


def test_a_recipe_layer_plans_as_a_home_and_as_a_target(b):
    # Recipe stages publish internal derived layers (hidden from names()); the next stage reads them and a rerun
    # plans into them again.
    make_layer(b, "stage_one", {"internal": True, "recipe_layer": True, "source_keys": [["id", "BIGINT"]]})
    spec = spec_for(b, "SELECT * FROM stage_one", into="stage_one_again")
    try:
        assert spec.kind("stage_one") == "layer"
    finally:
        close_spec(spec)
    again = spec_for(b, "items", into="stage_one")
    try:
        assert again.layer("stage_one") is not None
    finally:
        close_spec(again)


def test_an_empty_chunk_selection_plans_its_parent_and_chunk_keys(b):
    # A recipe whose chunk filter matches nothing yet must create a layer shaped like the one later rows fill.
    spec = spec_for(b, b.chunks("items", chars=3, field="t", where="id > 99"), into="late")
    try:
        check_layer(spec)
        assert [k for k, _ in spec.source_keys] == ["id", "chunk_field", "char_start", "char_end"]
    finally:
        close_spec(spec)


def test_an_empty_join_infers_no_keys_from_a_filter_table(b):
    # Two inputs: the filter table never supplies unit refs, so an empty run must not guess keys from it.
    b.add_table("terms", [{"id": "hold"}], key="id")
    spec = spec_for(b, "SELECT d.unit_ref FROM items d WHERE EXISTS (SELECT 1 FROM terms t WHERE t.id = 'go')", into="late")
    try:
        check_layer(spec)
        assert spec.source_keys == []
    finally:
        close_spec(spec)


def test_plan_and_run_agree_on_projected_expressions_view_overrides_and_warm_repeat(b):
    @laceleaf.tool(columns={"scored": int})
    def read_score(row):
        return {"scored": int(row["score"])}

    # 1. Projected non-home expression column changes invalidate in both plan() and run().
    s1 = b.run(read_score, over="SELECT unit_ref, id + 1 AS score FROM items", into="expr_out").summary
    assert (s1.processed, s1.reused, s1.rerun) == (3, 0, {})
    p_same = b.plan(read_score, over="SELECT unit_ref, id + 1 AS score FROM items", into="expr_out")
    assert (p_same.to_run, p_same.reused, p_same.rerun) == (0, 3, {})
    p_diff = b.plan(read_score, over="SELECT unit_ref, id + 4 AS score FROM items", into="expr_out")
    assert (p_diff.to_run, p_diff.reused, p_diff.rerun) == (3, 0, {"input changed": 3})
    s2 = b.run(read_score, over="SELECT unit_ref, id + 4 AS score FROM items", into="expr_out").summary
    assert (s2.processed, s2.reused, s2.rerun) == (3, 0, {"input changed": 3})
    s2_warm = b.run(read_score, over="SELECT unit_ref, id + 4 AS score FROM items", into="expr_out").summary
    assert (s2_warm.processed, s2_warm.reused, s2_warm.rerun) == (0, 3, {})

    # 2. View overriding a home column invalidates in both plan() and run(), and reverting back invalidates too.
    @laceleaf.tool(columns={"seen": str})
    def echo_t(row):
        return {"seen": str(row["t"])}

    b.save_view("items_v", "SELECT unit_ref, id, t FROM items")
    assert b.run(echo_t, over="items_v", into="v_out").summary.processed == 3
    assert (b.plan(echo_t, over="SELECT unit_ref FROM items_v", into="v_out").reused == 3)
    b.save_view("items_v", "SELECT unit_ref, id, upper(t) AS t FROM items")
    p_over = b.plan(echo_t, over="items_v", into="v_out")
    assert (p_over.to_run, p_over.reused, p_over.rerun) == (3, 0, {"input changed": 3})
    s_over = b.run(echo_t, over="items_v", into="v_out").summary
    assert (s_over.processed, s_over.reused, s_over.rerun) == (3, 0, {"input changed": 3})
    assert sorted(v for v, in b.sql("SELECT seen FROM v_out").fetchall()) == ["A", "B", "C"]
    b.save_view("items_v", "SELECT unit_ref, id, t FROM items")
    p_rev = b.plan(echo_t, over="items_v", into="v_out")
    assert (p_rev.to_run, p_rev.reused, p_rev.rerun) == (3, 0, {"input changed": 3})
    s_rev = b.run(echo_t, over="items_v", into="v_out").summary
    assert (s_rev.processed, s_rev.reused, s_rev.rerun) == (3, 0, {"input changed": 3})

    # 3. Plain warm repeat reuses all units without bumping the catalog revision.
    b.run(echo_t, over="items", into="plain_out")
    with b.core._read_rev() as rev:
        rev_before = rev.revision
    s_warm = b.run(echo_t, over="items", into="plain_out").summary
    with b.core._read_rev() as rev:
        rev_after = rev.revision
    assert (s_warm.processed, s_warm.reused, s_warm.rerun) == (0, 3, {})
    assert rev_after == rev_before


@pytest.mark.parametrize("mode", ["sql", "relation"])
def test_volatile_uuid_projection_replays_exact_value_then_reruns_on_change(tmp_path, mode):
    calls: list[str] = []

    @laceleaf.tool(columns={"seen": str})
    def echo(row):
        calls.append(str(row["sample"]))
        return {"seen": str(row["sample"])}

    with laceleaf.open(tmp_path / f"uuid_{mode}", create=True) as b:
        b.add_table("items", [{"id": 1}], key="id")

        def _over(sql: str):
            return b.sql(sql) if mode == "relation" else sql

        s1 = b.run(echo, over=_over("SELECT unit_ref, uuid()::varchar AS sample FROM items"), into="out").summary
        assert (s1.processed, s1.reused, s1.rerun) == (1, 0, {})
        u = b.sql("SELECT seen FROM out").fetchall()[0][0]
        assert calls == [u]

        calls.clear()
        replay_sql = f"SELECT unit_ref, '{u}' AS sample FROM items"
        p2 = b.plan(echo, over=_over(replay_sql), into="out")
        assert (p2.to_run, p2.reused, p2.rerun) == (0, 1, {})
        s2 = b.run(echo, over=_over(replay_sql), into="out").summary
        assert (s2.processed, s2.reused, s2.rerun) == (0, 1, {})
        assert calls == []
        assert b.sql("SELECT seen FROM out").fetchall() == [(u,)]

        calls.clear()
        u2 = f"{u}-changed"
        changed_sql = f"SELECT unit_ref, '{u2}' AS sample FROM items"
        p3 = b.plan(echo, over=_over(changed_sql), into="out")
        assert (p3.to_run, p3.reused, p3.rerun) == (1, 0, {"input changed": 1})
        s3 = b.run(echo, over=_over(changed_sql), into="out").summary
        assert (s3.processed, s3.reused, s3.rerun) == (1, 0, {"input changed": 1})
        assert calls == [u2]
        assert b.sql("SELECT seen FROM out").fetchall() == [(u2,)]


def test_volatile_random_projection_32_items_reuses_matching_and_recomputes_all_others(tmp_path):
    calls: list[str] = []

    @laceleaf.tool(columns={"seen": str})
    def echo(row):
        calls.append(str(row["sample"]))
        return {"seen": str(row["sample"])}

    with laceleaf.open(tmp_path / "rand32", create=True) as b:
        b.add_table("items", [{"id": i} for i in range(32)], key="id")

        s1 = b.run(
            echo,
            over="SELECT unit_ref, CASE WHEN random() < 0.5 THEN 'A' ELSE 'B' END AS sample FROM items",
            into="out",
        ).summary
        assert (s1.processed, s1.reused) == (32, 0)
        assert len(calls) == 32
        saved1 = b.sql("SELECT id, seen FROM out ORDER BY id").fetchall()
        n_a = sum(1 for _, v in saved1 if v == "A")
        n_b = sum(1 for _, v in saved1 if v == "B")
        assert n_a + n_b == 32

        calls.clear()
        expected_rerun = {"input changed": n_b} if n_b else {}
        p2 = b.plan(echo, over="SELECT unit_ref, 'A' AS sample FROM items", into="out")
        assert (p2.to_run, p2.reused, p2.rerun) == (n_b, n_a, expected_rerun)
        s2 = b.run(echo, over="SELECT unit_ref, 'A' AS sample FROM items", into="out").summary
        assert (s2.processed, s2.reused, s2.rerun) == (n_b, n_a, expected_rerun)
        assert len(calls) == n_b and all(v == "A" for v in calls)
        assert b.sql("SELECT id, seen FROM out ORDER BY id").fetchall() == [(i, "A") for i in range(32)]


def test_volatile_saved_view_binds_once_and_preserves_view_dependency(tmp_path):
    calls: list[str] = []

    @laceleaf.tool(columns={"seen": str})
    def echo(row):
        calls.append(str(row["sample"]))
        return {"seen": str(row["sample"])}

    with laceleaf.open(tmp_path / "view_uuid", create=True) as b:
        b.add_table("items", [{"id": 1}], key="id")
        b.save_view("v_uuid", "SELECT unit_ref, uuid()::varchar AS sample FROM items")

        s1 = b.run(echo, over="v_uuid", into="out").summary
        assert (s1.processed, s1.reused, s1.rerun) == (1, 0, {})
        u = b.sql("SELECT seen FROM out").fetchall()[0][0]
        assert calls == [u]
        with b.core._read_rev() as rev:
            assert "v_uuid" in rev.relations["out"].dependencies

        calls.clear()
        replay_sql = f"SELECT unit_ref, '{u}' AS sample FROM items"
        p2 = b.plan(echo, over=replay_sql, into="out")
        assert (p2.to_run, p2.reused, p2.rerun) == (0, 1, {})
        s2 = b.run(echo, over=replay_sql, into="out").summary
        assert (s2.processed, s2.reused, s2.rerun) == (0, 1, {})
        assert calls == []
        assert b.sql("SELECT seen FROM out").fetchall() == [(u,)]

        calls.clear()
        u2 = f"{u}-changed"
        changed_sql = f"SELECT unit_ref, '{u2}' AS sample FROM items"
        p3 = b.plan(echo, over=changed_sql, into="out")
        assert (p3.to_run, p3.reused, p3.rerun) == (1, 0, {"input changed": 1})
        s3 = b.run(echo, over=changed_sql, into="out").summary
        assert (s3.processed, s3.reused, s3.rerun) == (1, 0, {"input changed": 1})
        assert calls == [u2]
        assert b.sql("SELECT seen FROM out").fetchall() == [(u2,)]


def test_orders_itself_reuses_connection_with_exact_parity(b, monkeypatch):
    import duckdb
    import pyarrow as pa

    from laceleaf.pipeline.plan import _orders_itself

    cases = [
        ("SELECT * FROM items ORDER BY id", True),
        ("SELECT * FROM items", False),
        ("WITH c AS (SELECT * FROM items ORDER BY id) SELECT * FROM c", True),
        ("WITH c AS (SELECT * FROM items ORDER BY id) SELECT id, count(*) FROM c GROUP BY id", False),
        ("WITH c AS (FROM items ORDER BY id) SELECT * FROM (WITH c AS (FROM c) FROM c)", True),
        ("WITH a AS (FROM items), items AS (SELECT 1 AS id ORDER BY id) FROM a", False),
        ("SELECT * FROM (SELECT * FROM items ORDER BY id) sub", True),
        ("SELECT DISTINCT id FROM (FROM items ORDER BY id)", False),
        ("SELECT DISTINCT id FROM (FROM items ORDER BY id) ORDER BY id", True),
        ("SELECT id, count(*) FROM (FROM items ORDER BY id) GROUP BY ALL", False),
        ("SELECT id, count(*) FROM (FROM items ORDER BY id) GROUP BY ALL ORDER BY id", True),
        ("SELECT * FROM items WHERE id IN (SELECT id FROM items ORDER BY id)", False),
        ("SELECT * FROM (", False),
        ("SELECT 1; SELECT 2 ORDER BY 1", False),
        (b.sql("SELECT * FROM items ORDER BY id"), True),
        (b.sql("SELECT * FROM items"), False),
        (pa.table({"unit_ref": ["items:1.0"]}), True),
    ]
    at = pin(b)
    try:
        con = at.cursor()
        expected = [(_orders_itself(None, inp), want) for inp, want in cases]
        assert all(got == want for got, want in expected)
        warm = select(b, "SELECT * FROM items", at=at)
        warm.close()

        def _forbid_connect(*args, **kwargs):
            raise AssertionError("duckdb.connect() must not be called when a connection is provided")

        monkeypatch.setattr(duckdb, "connect", _forbid_connect)
        for (inp, want), (fallback_got, _) in zip(cases, expected, strict=True):
            got = _orders_itself(con, inp)
            assert got == want == fallback_got, inp
        sel = select(b, "SELECT * FROM items ORDER BY id", at=at)
        assert sel.ordered is True
        sel.close()
    finally:
        at.close()


def test_plan_fast_paths_preserve_base_ref_and_superseded_status_parity(b):
    from laceleaf.pipeline.plan import STATUS_COLUMNS, _frozen_status, status_sql

    # Plain SQL selection skips _base regexes and chunk_parent scan while still catching stale refs.
    plain = spec_for(b, "SELECT unit_ref, t FROM items WHERE id <= 2", into="tagged")
    assert plain.sel_has_tilde is False and plain.homes == ["items"]
    close_spec(plain)

    with pytest.raises(laceleaf.LaceleafError) as stale_exc:
        spec_for(b, "SELECT 'items:999.0' AS unit_ref", into="tagged")
    assert stale_exc.value.code == "gone"

    # Non-plain refs (#span, page p, chunk ~) still normalize through _base / chunk_parent accurately.
    for ref in ("items:1.0#0-1", "items:1p1.0"):
        sp = spec_for(b, f"SELECT '{ref}' AS unit_ref", into="tagged")
        assert sp.sel_has_tilde is False and sp.homes == ["items"]
        close_spec(sp)

    chunk_spec = spec_for(b, "SELECT 'items:1~t:0-1.0' AS unit_ref", into="tagged")
    assert chunk_spec.sel_has_tilde is True and chunk_spec.homes == ["items"]
    check_layer(chunk_spec)
    assert [c for c, _ in chunk_spec.source_keys] == ["id", "chunk_field", "char_start", "char_end"]
    close_spec(chunk_spec)

    # status_sql + _frozen_status preserve exact schema, superseded live rows, and single-materialization reuse.
    b.run(tag, over="items", into="tagged", columns={"tag": str})
    b.add_table("items", [{"id": 1, "t": "a2"}, {"id": 2, "t": "b"}, {"id": 3, "t": "c"}], key="id")
    spec = spec_for(b, "items", into="tagged")
    try:
        check_layer(spec)
        sql = status_sql(spec, "tagged")
        assert "WITH _sv AS MATERIALIZED" in sql
        desc = [(str(r[0]), str(r[1])) for r in spec.con.execute(f"DESCRIBE ({sql})").fetchall()]
        assert desc == [*STATUS_COLUMNS, ("source_sig", "VARCHAR")]
        rows = {str(r[0]): (str(r[1]), bool(r[13]), r[14]) for r in spec.con.execute(sql).fetchall()}
        assert rows["items:1.0"][1] is True and rows["items:1.0"][2] == "plain"   # superseded live row retained
        assert rows["items:2.0"] == ("done", False, "plain")

        f1 = _frozen_status(spec, "tagged")
        f2 = _frozen_status(spec, "tagged")
        assert f1 == f2 and len(spec.frozen_statuses) == 1
        counts = count_plan(spec)
        assert (counts["run"], counts["reuse"], counts["rerun"]) == (1, 2, {"input changed": 1})
    finally:
        close_spec(spec)
