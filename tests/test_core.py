"""The storage core: unified relation model, write policies, dependency graph, and static export."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import pytest

from laceleaf.core import bind as core_bind
from laceleaf.core import dep_cache as core_dep_cache
from laceleaf.core.dep_cache import extract_sql_dependencies
from laceleaf.core.engine import (
    Core,
    check_drop,
    dependents,
    export_static_manifest,
    pin_inputs,
    refresh_order,
    stale_targets,
)
from laceleaf.errors import LaceleafError
from laceleaf.storage.catalog import RelationDescriptor
from laceleaf.storage.sqlite import SQLiteCatalog


@pytest.fixture
def core_env(tmp_path: Path) -> tuple[SQLiteCatalog, Core, Path]:
    root = tmp_path / "bucket"
    cat = SQLiteCatalog(root)
    return cat, Core(cat, root), root


# ---------------------------------------------------------------------------
# 1. Dependency graph tests (single graph for drop, refresh, staleness, cycles)
# ---------------------------------------------------------------------------

def test_dependency_graph_drop_order_refresh_order_and_deep_chain() -> None:
    rels = {
        "awards": RelationDescriptor("awards", (("id", "BIGINT"),), "keyed", ("p1.parquet",)),
        "entities": RelationDescriptor("entities", (("id", "BIGINT"),), "keyed", ("p2.parquet",)),
        "extracted": RelationDescriptor(
            "extracted", (("val", "VARCHAR"),), "derived", ("p3.parquet",), dependencies=("awards", "entities")
        ),
        "mentions": RelationDescriptor(
            "mentions", (), "view", (), dependencies=("extracted", "awards"), meta={"sql": "SELECT 1"}
        ),
        "summary": RelationDescriptor(
            "summary", (), "view", (), dependencies=("mentions",), meta={"sql": "SELECT 1"}
        ),
    }

    dep_order = dependents(rels, "awards")
    assert dep_order == ["summary", "mentions", "extracted"]

    with pytest.raises(LaceleafError) as exc:
        check_drop(rels, "awards")
    assert exc.value.code == "has_dependents"
    msg = str(exc.value)
    assert msg.index("summary") < msg.index("mentions") < msg.index("extracted")

    check_drop(rels, "summary")

    ref_order = refresh_order(rels, "summary")
    assert ref_order.index("awards") < ref_order.index("extracted")
    assert ref_order.index("entities") < ref_order.index("extracted")
    assert ref_order.index("extracted") < ref_order.index("mentions") < ref_order.index("summary")
    assert stale_targets(rels, ["entities"]) == ["extracted", "mentions", "summary"]

    deep: dict[str, RelationDescriptor] = {
        "v0": RelationDescriptor("v0", (("id", "BIGINT"),), "keyed", ("p0.parquet",))
    }
    for i in range(1, 1201):
        deep[f"v{i}"] = RelationDescriptor(
            f"v{i}", (), "view", (), dependencies=(f"v{i - 1}",), meta={"sql": f"SELECT * FROM v{i - 1}"}
        )
    deep_deps = dependents(deep, "v0")
    assert len(deep_deps) == 1200
    assert deep_deps[0] == "v1200" and deep_deps[-1] == "v1"


def test_dependency_graph_rejects_cycles_and_missing_dependencies(core_env) -> None:
    _, core, _ = core_env
    core.write_keyed("a", [{"id": 1, "v": "x"}], keys=["id"])
    core.save_view("v1", "SELECT * FROM a", dependencies=["a"])
    core.save_view("v2", "SELECT * FROM v1", dependencies=["v1"])

    with pytest.raises(LaceleafError) as exc:
        core.save_view("v1", "SELECT * FROM v2", dependencies=["v2"])
    assert exc.value.code == "cycle"

    with pytest.raises(LaceleafError) as exc2:
        core.save_view("v3", "SELECT * FROM ghost", dependencies=["ghost"])
    assert exc2.value.code in ("invalid_sql", "unknown_name")


# ---------------------------------------------------------------------------
# 2. Unified relation model & write policies
# ---------------------------------------------------------------------------

def test_keyed_policy_upsert_replace_delete_and_stable_unit_refs(core_env) -> None:
    _, core, _ = core_env
    s1 = core.write_keyed(
        "awards",
        [{"id": "A-1", "vendor": "Acme", "amount": 100}, {"id": "A-2", "vendor": "Beta", "amount": 200}],
        keys=["id"],
    )
    assert (s1.added, s1.changed, s1.unchanged, s1.removed) == (2, 0, 0, 0)
    rows1 = {r["id"]: r for r in core.query_rows("SELECT * FROM awards")}
    ref_a1_v0 = rows1["A-1"]["unit_ref"]
    ref_a2_v0 = rows1["A-2"]["unit_ref"]

    s2 = core.write_keyed(
        "awards",
        [{"id": "A-1", "vendor": "Acme Corp", "amount": 100}, {"id": "A-2", "vendor": "Beta", "amount": 200}],
        keys=["id"],
    )
    assert (s2.added, s2.changed, s2.unchanged, s2.removed) == (0, 1, 1, 0)
    rows2 = {r["id"]: r for r in core.query_rows("SELECT * FROM awards")}
    assert rows2["A-1"]["unit_ref"] != ref_a1_v0
    assert rows2["A-1"]["unit_ref"].split(".")[0] == ref_a1_v0.split(".")[0]
    assert rows2["A-2"]["unit_ref"] == ref_a2_v0

    s3 = core.delete_rows("awards", keys=["A-1"])
    assert (s3.removed, s3.unchanged) == (1, 1)
    rows3 = core.query_rows("SELECT * FROM awards")
    assert len(rows3) == 1 and rows3[0]["unit_ref"] == ref_a2_v0

    s4 = core.write_keyed("awards", [{"id": "A-3", "vendor": "Gamma", "amount": 300}], keys=["id"], mode="replace")
    assert (s4.added, s4.removed) == (1, 1)
    assert [r["id"] for r in core.query_rows("SELECT * FROM awards")] == ["A-3"]


def test_derived_policy_short_commit_post_commit_staleness_and_rerun_dedupe(core_env) -> None:
    """Short-commit stale exclusion on direct keyed source, post-commit read staleness, and rerun dedupe."""
    cat, core, _ = core_env
    core.write_keyed("awards", [{"id": 1, "text": "old one"}, {"id": 2, "text": "old two"}], keys=["id"])

    with cat.read() as pinned:
        pin1 = pin_inputs(pinned, sources=["awards"])
        input_rows = core.query_rows("SELECT unit_ref, id, text FROM awards ORDER BY id", rev=pinned)
    ref1_old = input_rows[0]["unit_ref"]
    ref2_old = input_rows[1]["unit_ref"]

    # Unrelated append + edit award 1 while compute runs lock-free: award 1 is stale, award 2 still publishes
    s_dec = core.write_keyed("decisions", [{"decision_id": 1, "verdict": "noted"}], keys=["decision_id"])
    assert s_dec.added == 1
    core.write_keyed("awards", [{"id": 1, "text": "corrected one"}], keys=["id"])

    pub = core.publish_derived(
        "summaries",
        rows=[
            {"input_unit_ref": ref1_old, "id": 1, "answer": "ans-old-1"},
            {"input_unit_ref": ref2_old, "id": 2, "answer": "ans-old-2"},
        ],
        pin=pin1,
        cite_columns=["cite"],
    )
    assert (pub.published, pub.stale) == (1, 1)
    assert [r["decision_id"] for r in core.query_rows("SELECT decision_id FROM decisions")] == [1]
    assert core.query_rows("SELECT id, answer FROM summaries ORDER BY id") == [{"id": 2, "answer": "ans-old-2"}]

    # Rerunning the same live input_unit_ref supersedes batch 1 cleanly (multi-row output preserved)
    with cat.read() as rev_now:
        pin2 = pin_inputs(rev_now, sources=["awards"])
    pub2 = core.publish_derived(
        "summaries",
        rows=[
            {"input_unit_ref": ref2_old, "id": 2, "answer": "ans-v2-a"},
            {"input_unit_ref": ref2_old, "id": 2, "answer": "ans-v2-b"},
        ],
        pin=pin2,
    )
    assert (pub2.published, pub2.stale) == (2, 0)
    assert core.query_rows("SELECT id, answer FROM summaries ORDER BY answer") == [
        {"id": 2, "answer": "ans-v2-a"},
        {"id": 2, "answer": "ans-v2-b"},
    ]

    # Editing or deleting award 2 AFTER commit immediately excludes its stale derived rows on read
    core.write_keyed("awards", [{"id": 2, "text": "corrected two"}], keys=["id"])
    assert core.query_rows("SELECT * FROM summaries") == []


# ---------------------------------------------------------------------------
# 3. Drop guard, snapshot isolation, reclaim, static export, and delta parts
# ---------------------------------------------------------------------------

def test_export_static_manifest_pins_older_revision_and_reclaim_respects_active_pin(core_env) -> None:
    cat, core, _ = core_env
    core.write_keyed(
        "awards",
        [{"id": 1, "vendor": "Acme"}],
        keys=["id"],
        cite_columns=["evidence"],
        extra_schema={"evidence": "VARCHAR"},
    )

    with cat.read() as pinned:
        pinned_parts = set(pinned.relations["awards"].parts)
        core.write_keyed("awards", [{"id": 1, "vendor": "Acme Updated"}], keys=["id"], mode="replace")

        unlinked_during_pin: list[str] = []
        cat.reclaim(list(pinned_parts), unlink=unlinked_during_pin.append)
        assert unlinked_during_pin == []

        manifest = export_static_manifest(pinned)
        assert manifest["revision"] == pinned.revision
        assert manifest["relations"]["awards"]["policy"] == "keyed"
        assert manifest["relations"]["awards"]["keys"] == ["id"]
        assert manifest["relations"]["awards"]["cite_columns"] == ["evidence"]
        assert set(manifest["relations"]["awards"]["parts"]) == pinned_parts

    unlinked_after_pin: list[str] = []
    cat.reclaim(list(pinned_parts), unlink=unlinked_after_pin.append)
    assert set(unlinked_after_pin) == pinned_parts


def test_keyed_single_row_edit_and_delete_write_delta_parts_and_compact(core_env) -> None:
    """1-row edit/delete append 1-row delta parts; delete_rows compacts >max_parts."""
    cat, core, root = core_env
    initial = [{"id": i, "vendor": f"Vendor-{i}", "amount": i * 10} for i in range(1, 501)]
    core.write_keyed("awards", initial, keys=["id"])
    with cat.read() as rev0:
        base_parts = rev0.relations["awards"].parts
    assert len(base_parts) == 1

    s_edit = core.write_keyed("awards", [{"id": 42, "vendor": "Vendor-42-Edited", "amount": 999}], keys=["id"])
    assert (s_edit.added, s_edit.changed, s_edit.unchanged, s_edit.removed) == (0, 1, 0, 0)
    with cat.read() as rev1:
        parts1 = rev1.relations["awards"].parts
    assert len(parts1) == 2 and parts1[0] == base_parts[0]
    assert pq.read_metadata(root / "data" / parts1[1]).num_rows == 1

    s_del = core.delete_rows("awards", keys=[100])
    assert (s_del.removed, s_del.unchanged) == (1, 499)
    with cat.read() as rev2:
        parts2 = rev2.relations["awards"].parts
    assert len(parts2) == 3 and parts2[0] == base_parts[0]
    assert pq.read_metadata(root / "data" / parts2[2]).num_rows == 1

    # Repeated deletes past max_parts=3 trigger compaction down to 1 part
    for k in (101, 102, 103):
        core.delete_rows("awards", keys=[k], max_parts=3)
    with cat.read() as rev3:
        assert len(rev3.relations["awards"].parts) <= 3
    assert core.query_rows("SELECT count(*) AS n FROM awards")[0]["n"] == 496


def test_sql_views_dependency_extraction_injection_guard_and_safe_redefinition(core_env) -> None:
    """CTE/comment deps, single-SELECT guard, atomic view redefinition."""
    _, core, _ = core_env
    core.write_keyed("real_src", [{"id": 1, "x": "ok", "y": "keep"}], keys=["id"])
    core.write_keyed("shadowed", [{"id": 1, "x": "other"}], keys=["id"])
    core.write_keyed("commented", [{"id": 1, "x": "ignored"}], keys=["id"])

    sql = """
    -- SELECT * FROM commented
    WITH shadowed AS (SELECT id, x, y FROM real_src)
    SELECT id, x, y FROM shadowed;
    """
    core.save_view("v_clean", sql)
    with core.catalog.read() as rev:
        assert rev.relations["v_clean"].dependencies == ("real_src",)

    core.drop("shadowed")
    core.drop("commented")
    with pytest.raises(LaceleafError) as exc:
        core.drop("real_src")
    assert exc.value.code == "has_dependents"

    # Multi-statement SQL injection refused on both auto-deps and explicit-deps
    for evil in (
        "SELECT id FROM real_src; CREATE TABLE injected(x INT)",
        "SELECT id FROM real_src; DROP TABLE IF EXISTS real_src",
        "SELECT 1 AS a) LIMIT 0; DROP VIEW v_clean; SELECT * FROM (SELECT 1 AS a",
    ):
        with pytest.raises(LaceleafError) as exc_inj:
            core.save_view("v_evil", evil)
        assert exc_inj.value.code == "invalid_sql"
        with pytest.raises(LaceleafError) as exc_inj2:
            core.save_view("v_evil", evil, dependencies=["real_src"])
        assert exc_inj2.value.code == "invalid_sql"

    # Redefining `v_clean` dropping column `y` that `v_child` depends on fails atomically without bricking catalog
    core.save_view("v_child", "SELECT id, y FROM v_clean")
    with pytest.raises(LaceleafError) as exc_redef:
        core.save_view("v_clean", "SELECT id, x FROM real_src")
    assert exc_redef.value.code == "invalid_sql"
    # Catalog remains healthy and `v_child` still reads cleanly
    assert core.query_rows("SELECT id, y FROM v_child") == [{"id": 1, "y": "keep"}]


def test_schema_strictness_reserved_cols_case_collision_noop_and_empty_replace(core_env) -> None:
    """Writes widen or refuse mismatched types and refuse reserved, colliding or duplicate names; a no-op write is free."""
    cat, core, _ = core_env

    # Mixed int + float promotes to DOUBLE without truncating 10.5
    core.write_keyed("mixed", [{"id": 1, "val": 10}, {"id": 2, "val": 10.5}], keys=["id"])
    assert core.query_rows("SELECT id, val FROM mixed ORDER BY id") == [{"id": 1, "val": 10.0}, {"id": 2, "val": 10.5}]

    # Non-primitive VARCHAR[] via extra_schema works cleanly
    core.write_keyed("tagged", [{"id": 1, "tags": ["a", "b"]}], keys=["id"], extra_schema={"tags": "VARCHAR[]"})
    assert core.query_rows("SELECT tags FROM tagged") == [{"tags": ["a", "b"]}]

    # Type mismatch raises LaceleafError("type_mismatch"), not raw ArrowInvalid; extra column raises columns_differ
    with pytest.raises(LaceleafError) as exc_tm:
        core.write_keyed("mixed", [{"id": "not_an_int", "val": 1.0}], keys=["id"])
    assert exc_tm.value.code == "type_mismatch"
    with pytest.raises(LaceleafError) as exc_cd:
        core.write_keyed("mixed", [{"id": 3, "val": 2.0, "extra": "nope"}], keys=["id"])
    assert exc_cd.value.code == "columns_differ"

    # Reserved columns rejected
    for bad_row in ({"id": 1, "unit_ref": "SPOOFED"}, {"id": 1, "_laceleaf_deleted": True}):
        with pytest.raises(LaceleafError) as exc_res:
            core.write_keyed("poison", [bad_row], keys=["id"])
        assert exc_res.value.code == "invalid_argument"

    # Case-colliding relation name rejected
    core.write_keyed("MyTable", [{"id": 1, "v": "x"}], keys=["id"])
    with pytest.raises(LaceleafError) as exc_case:
        core.write_keyed("mytable", [{"id": 1, "v": "y"}], keys=["id"])
    assert exc_case.value.code == "name_collision"

    # Duplicate keys in one batch rejected
    with pytest.raises(LaceleafError) as exc_dup:
        core.write_keyed("dups", [{"id": 1, "v": "a"}, {"id": 1, "v": "b"}], keys=["id"])
    assert exc_dup.value.code == "duplicate_key"

    # A no-op write changes nothing
    s_noop = core.write_keyed("MyTable", [{"id": 1, "v": "x"}], keys=["id"])
    assert (s_noop.added, s_noop.changed, s_noop.unchanged) == (0, 0, 1)

    # Empty keyed replace leaves parts=() instead of a 0-row Parquet file
    core.write_keyed("MyTable", [], keys=["id"], mode="replace")
    with cat.read() as empty_rev:
        assert empty_rev.relations["MyTable"].parts == ()
    assert core.query_rows("SELECT * FROM MyTable") == []


def test_keyed_optimistic_concurrency_and_delta_compaction(core_env) -> None:
    cat, core, _ = core_env
    core.write_keyed("awards", [{"id": 1, "v": "a"}, {"id": 2, "v": "b"}], keys=["id"])
    refs = {r["id"]: r["unit_ref"] for r in core.query_rows("SELECT id, unit_ref FROM awards")}

    core.write_keyed("awards", [{"id": 1, "v": "a1"}], keys=["id"], expected_unit_refs={1: refs[1]})
    core.write_keyed("awards", [{"id": 2, "v": "b1"}], keys=["id"], expected_unit_refs={2: refs[2]})
    assert core.query_rows("SELECT id, v FROM awards ORDER BY id") == [{"id": 1, "v": "a1"}, {"id": 2, "v": "b1"}]

    with pytest.raises(LaceleafError) as exc:
        core.write_keyed("awards", [{"id": 1, "v": "stale"}], keys=["id"], expected_unit_refs={1: refs[1]})
    assert exc.value.code == "conflict"
    assert core.query_rows("SELECT v FROM awards WHERE id = 1") == [{"v": "a1"}]

    for step in range(4):
        core.write_keyed("awards", [{"id": 1, "v": f"step-{step}"}], keys=["id"], max_parts=3)
    with cat.read() as rev:
        assert len(rev.relations["awards"].parts) <= 3
    assert core.query_rows("SELECT id, v FROM awards ORDER BY id") == [
        {"id": 1, "v": "step-3"},
        {"id": 2, "v": "b1"},
    ]


def test_derived_reference_change_invalidates_batch_and_files_policy_stores_raw_bytes_only(core_env) -> None:
    cat, core, _ = core_env
    core.write_files(
        "files",
        [{"file": "a.pdf", "sha256": "abc123", "blob": "abc123.pdf", "scope": ""}],
    )
    assert core.query_rows("SELECT file, sha256, blob, scope FROM files") == [
        {"file": "a.pdf", "sha256": "abc123", "blob": "abc123.pdf", "scope": ""}
    ]
    core.write_keyed("awards", [{"id": 1, "vendor": "Acme"}], keys=["id"])
    core.write_keyed("rules", [{"rule_id": 1, "pattern": "Acme"}], keys=["rule_id"])

    with cat.read() as pinned:
        pin = pin_inputs(pinned, sources=["awards"], references=["rules"])
        award_ref = core.query_rows("SELECT unit_ref FROM awards", rev=pinned)[0]["unit_ref"]

    core.write_keyed("rules", [{"rule_id": 1, "pattern": "Acme Corp"}], keys=["rule_id"])

    pub = core.publish_derived(
        "matches",
        rows=[{"input_unit_ref": award_ref, "id": 1, "matched": "yes"}],
        pin=pin,
    )
    assert (pub.published, pub.stale) == (0, 1)
    assert core.query_rows("SELECT * FROM matches") == []


def test_row_identity_never_reused_across_drop_and_recreate_or_renamed_key(core_env) -> None:
    """Dropping a keyed table and recreating it (same or renamed key) never reuses unit_ref."""
    _, core, _ = core_env
    core.write_keyed("awards", [{"id": 7}], keys=["id"])
    keyed_ref = core.query_rows("SELECT unit_ref FROM awards")[0]["unit_ref"]
    core.drop("awards")

    core.write_keyed("awards", [{"id": 7}], keys=["id"])
    row_1 = core.query_rows("SELECT unit_ref, id FROM awards")[0]
    assert row_1["unit_ref"] != keyed_ref

    core.drop("awards")
    core.write_keyed("awards", [{"id2": 7}], keys=["id2"])
    row_2 = core.query_rows("SELECT unit_ref, id2 FROM awards")[0]
    assert row_2["unit_ref"] not in (keyed_ref, row_1["unit_ref"])


def test_named_view_reference_detects_edit_and_restore_while_ignoring_unrelated_append(core_env) -> None:
    """Transitive equality catches edits and snapshot restore; unrelated append still publishes."""
    cat, core, _ = core_env
    core.write_keyed("base", [{"id": 1}], keys=["id"])
    core.write_keyed("rules", [{"id": 1, "v": "old"}], keys=["id"])
    core.save_view("rules_view", "SELECT * FROM rules")
    uid = core.query_rows("SELECT unit_ref FROM base")[0]["unit_ref"]

    # 1. Unrelated append to `decisions` does NOT invalidate `rules_view`
    with cat.read() as r1:
        pin1 = pin_inputs(r1, sources=["base"], references=["rules_view"])
    core.write_keyed("decisions", [{"decision_id": 1, "note": "unrelated"}], keys=["decision_id"])
    ok = core.publish_derived("answer", [{"input_unit_ref": uid, "v": "old"}], pin=pin1)
    assert (ok.published, ok.stale) == (1, 0)
    core.snapshot("snap_old")

    # 2. Editing underlying `rules` behind `rules_view` marks batch stale
    with cat.read() as r2:
        pin2 = pin_inputs(r2, sources=["base"], references=["rules_view"])
    core.write_keyed("rules", [{"id": 1, "v": "new"}], keys=["id"])
    stale_edit = core.publish_derived("answer", [{"input_unit_ref": uid, "v": "old"}], pin=pin2)
    assert (stale_edit.published, stale_edit.stale) == (0, 1)

    # 3. Restoring an older snapshot during a run marks batch stale even though restored state predates pin
    with cat.read() as r3:
        pin3 = pin_inputs(r3, sources=["base"], references=["rules_view"])
    core.restore("snap_old")
    stale_restore = core.publish_derived("answer", [{"input_unit_ref": uid, "v": "new"}], pin=pin3)
    assert (stale_restore.published, stale_restore.stale) == (0, 1)
    assert core.query_rows("SELECT v FROM answer") == [{"v": "old"}]


def test_driving_view_redefinition_and_join_input_change_invalidate_batch(core_env) -> None:
    """Driving view pins transitive identity (redefinition and joined-table edits both invalidate)."""
    cat, core, _ = core_env
    core.write_keyed("base", [{"id": 1}], keys=["id"])
    core.write_keyed("weights", [{"id": 1, "w": 10}], keys=["id"])
    core.save_view("v_expr", "SELECT unit_ref, id + 1 AS score FROM base")
    core.save_view("v_join", "SELECT b.unit_ref, b.id, w.w FROM base b JOIN weights w USING (id)")

    # 1. Unrelated append to `decisions` still allows driving view batch to publish
    with cat.read() as r0:
        pin_ok = pin_inputs(r0, sources=["v_expr"])
        uid = core.query_rows("SELECT unit_ref FROM v_expr", rev=r0)[0]["unit_ref"]
    core.write_keyed("decisions", [{"decision_id": 1, "note": "unrelated"}], keys=["decision_id"])
    ok = core.publish_derived("expr_out", [{"input_unit_ref": uid, "score": 2}], pin=pin_ok)
    assert (ok.published, ok.stale) == (1, 0)

    # 2. Redefining driving view SQL (`id + 1` -> `id + 4`) marks batch stale even though `unit_ref` is unchanged
    with cat.read() as r1:
        pin_redef = pin_inputs(r1, sources=["v_expr"])
    core.save_view("v_expr", "SELECT unit_ref, id + 4 AS score FROM base")
    stale_redef = core.publish_derived("expr_out", [{"input_unit_ref": uid, "score": 2}], pin=pin_redef)
    assert (stale_redef.published, stale_redef.stale) == (0, 1)
    assert core.query_rows("SELECT score FROM expr_out") == [{"score": 2}]

    # 3. Editing joined table `weights` behind driving view `v_join` marks batch stale even though `base.unit_ref` is unchanged
    with cat.read() as r2:
        pin_join = pin_inputs(r2, sources=["v_join"])
    core.write_keyed("weights", [{"id": 1, "w": 99}], keys=["id"])
    stale_join = core.publish_derived("join_out", [{"input_unit_ref": uid, "w": 10}], pin=pin_join)
    assert (stale_join.published, stale_join.stale) == (0, 1)
    assert core.query_rows("SELECT * FROM join_out") == []


def test_keyed_restore_then_reedit_never_collides_unit_ref_and_whole_source_batch_checks_identity(core_env) -> None:
    """Restore + re-edit allocates a fresh monotonic generation; derived rows without input_unit_ref check source identity."""
    cat, core, _ = core_env
    core.write_keyed("base", [{"id": 1, "val": "v1"}], keys=["id"])
    core.snapshot("s1")

    core.write_keyed("base", [{"id": 1, "val": "v2"}], keys=["id"])
    with cat.read() as r_v2:
        pin_v2 = pin_inputs(r_v2, sources=["base"])
        ref_v2 = core.query_rows("SELECT unit_ref FROM base", rev=r_v2)[0]["unit_ref"]

    # Restore s1 and edit to v3: unit_ref must NOT reuse ref_v2
    core.restore("s1")
    core.write_keyed("base", [{"id": 1, "val": "v3"}], keys=["id"])
    ref_v3 = core.query_rows("SELECT unit_ref FROM base")[0]["unit_ref"]
    assert ref_v3 != ref_v2

    stale_unit = core.publish_derived("per_unit", [{"input_unit_ref": ref_v2, "val": "v2"}], pin=pin_v2)
    assert (stale_unit.published, stale_unit.stale) == (0, 1)

    # Whole-table derived output (no input_unit_ref) invalidates when `base` changes, ignores unrelated append
    with cat.read() as r_agg:
        pin_agg = pin_inputs(r_agg, sources=["base"])
    core.write_keyed("decisions", [{"decision_id": 1, "note": "unrelated"}], keys=["decision_id"])
    ok_agg = core.publish_derived("totals", [{"total": 1}], pin=pin_agg)
    assert (ok_agg.published, ok_agg.stale) == (1, 0)

    with cat.read() as r_agg2:
        pin_agg2 = pin_inputs(r_agg2, sources=["base"])
    core.write_keyed("base", [{"id": 2, "val": "v4"}], keys=["id"])
    stale_agg = core.publish_derived("totals", [{"total": 1}], pin=pin_agg2)
    assert (stale_agg.published, stale_agg.stale) == (0, 1)


def test_empty_rerun_clears_only_completed_unit_without_erasing_neighbor(core_env) -> None:
    """Empty batch without completed_source_refs fails closed; explicit list scopes clearing."""
    cat, core, _ = core_env
    core.write_keyed("base", [{"id": 1}, {"id": 2}], keys=["id"])
    rows = core.query_rows("SELECT id, unit_ref FROM base ORDER BY id")
    u1, u2 = rows[0]["unit_ref"], rows[1]["unit_ref"]

    with cat.read() as r:
        pin = pin_inputs(r, sources=["base"])
    core.publish_derived("answer", [{"input_unit_ref": u1, "v": 23}, {"input_unit_ref": u2, "v": 99}], pin=pin)
    assert core.query_rows("SELECT v FROM answer ORDER BY v") == [{"v": 23}, {"v": 99}]

    # Publishing unit 1's rows without completed_source_refs leaves unit 2 intact
    core.publish_derived("answer", [{"input_unit_ref": u1, "v": 24}], pin=pin)
    assert core.query_rows("SELECT v FROM answer ORDER BY v") == [{"v": 24}, {"v": 99}]

    # Omitting completed_source_refs on an empty batch fails closed without touching existing answers
    with pytest.raises(LaceleafError) as exc_empty:
        core.publish_derived("answer", [], pin=pin)
    assert exc_empty.value.code == "invalid_argument"
    assert core.query_rows("SELECT v FROM answer ORDER BY v") == [{"v": 24}, {"v": 99}]

    # Explicit empty completed_source_refs=[] is a clean no-op preserving both units
    noop = core.publish_derived("answer", [], pin=pin, completed_source_refs=[])
    assert (noop.published, noop.stale) == (0, 0)
    assert core.query_rows("SELECT v FROM answer ORDER BY v") == [{"v": 24}, {"v": 99}]

    # Clearing ONLY u1 via completed_source_refs leaves u2 intact
    core.publish_derived("answer", [], pin=pin, completed_source_refs=[u1])
    assert core.query_rows("SELECT v FROM answer ORDER BY v") == [{"v": 99}]

    # Explicitly naming u2 clears u2 cleanly
    core.publish_derived("answer", [], pin=pin, completed_source_refs=[u2])
    assert core.query_rows("SELECT v FROM answer") == []


def test_save_view_never_suppresses_bound_sql_dependencies(core_env) -> None:
    """Explicit dependencies=[] cannot hide bound SQL inputs."""
    cat, core, _ = core_env
    core.write_keyed("base", [{"id": 1}], keys=["id"])
    core.save_view("vv", "SELECT * FROM base", dependencies=[])
    with cat.read() as r:
        assert r.relations["vv"].dependencies == ("base",)
    with pytest.raises(LaceleafError) as exc:
        core.drop("base")
    assert exc.value.code == "has_dependents"


def test_reference_rows_never_keep_removed_driving_row_visible(core_env) -> None:
    """_scan_sql filters input_unit_ref against driving sources only, never named references."""
    cat, core, _ = core_env
    core.write_keyed("episodes", [{"id": 1, "name": "ep1"}, {"id": 2, "name": "ep2"}], keys=["id"])
    core.save_view("selected", "SELECT unit_ref, id, name FROM episodes WHERE id = 1")

    with cat.read() as r:
        pin = pin_inputs(r, sources=["selected"], references=["episodes"])
        u1 = core.query_rows("SELECT unit_ref FROM selected", rev=r)[0]["unit_ref"]

    pub = core.publish_derived("answers", [{"input_unit_ref": u1, "score": 10}], pin=pin)
    assert (pub.published, pub.stale) == (1, 0)
    assert core.query_rows("SELECT score FROM answers") == [{"score": 10}]

    # Redefine driving view `selected` to exclude episode 1 while episode 1 still lives in reference `episodes`
    core.save_view("selected", "SELECT unit_ref, id, name FROM episodes WHERE id = 2")
    assert core.query_rows("SELECT score FROM answers") == []

    # Redefine driving view `selected` to drop `unit_ref` entirely: source-linked rows must stay hidden
    core.save_view("selected", "SELECT id, name FROM episodes WHERE id = 1")
    assert core.query_rows("SELECT score FROM answers") == []


def test_dropped_pinned_input_reports_stale_instead_of_unknown_relation(core_env) -> None:
    """Dropping a pinned reference before first publish returns stale instead of raising."""
    cat, core, _ = core_env
    core.write_keyed("episodes", [{"id": 1}], keys=["id"])
    core.write_keyed("rules", [{"id": 1, "v": "old"}], keys=["id"])

    with cat.read() as r:
        pin = pin_inputs(r, sources=["episodes"], references=["rules"])
        u1 = core.query_rows("SELECT unit_ref FROM episodes", rev=r)[0]["unit_ref"]

    core.drop("rules")
    pub = core.publish_derived("answers", [{"input_unit_ref": u1, "v": "old"}], pin=pin)
    assert (pub.published, pub.stale) == (0, 1)
    with cat.read() as after:
        assert "answers" not in after.relations


def test_initial_empty_derived_publish_with_and_without_declared_schema(core_env) -> None:
    """Initial empty unit works both with declared extra_schema and with deferred inference."""
    cat, core, _ = core_env
    core.write_keyed("episodes", [{"id": 1}, {"id": 2}], keys=["id"])
    rows = core.query_rows("SELECT id, unit_ref FROM episodes ORDER BY id")
    u1, u2 = rows[0]["unit_ref"], rows[1]["unit_ref"]

    with cat.read() as r:
        pin = pin_inputs(r, sources=["episodes"])

    # 1. With declared schema (tools.py path): empty first unit persists declared columns, queryable immediately, second unit succeeds
    declared = {"input_unit_ref": "VARCHAR", "val": "BIGINT"}
    p_decl_empty = core.publish_derived(
        "answers_declared",
        [],
        pin=pin,
        completed_source_refs=[u1],
        extra_schema=declared,
    )
    assert (p_decl_empty.published, p_decl_empty.stale) == (0, 0)
    assert core.query_rows("SELECT unit_ref, input_unit_ref, val FROM answers_declared") == []
    p_decl_real = core.publish_derived(
        "answers_declared",
        [{"input_unit_ref": u2, "val": 42}],
        pin=pin,
        completed_source_refs=[u2],
        extra_schema=declared,
    )
    assert (p_decl_real.published, p_decl_real.stale) == (1, 0)
    assert core.query_rows("SELECT val FROM answers_declared") == [{"val": 42}]

    # 2. Without declared schema: empty first unit does not freeze empty schema, second unit infers schema and publishes
    p_inf_empty = core.publish_derived("answers_inferred", [], pin=pin, completed_source_refs=[u1])
    assert (p_inf_empty.published, p_inf_empty.stale) == (0, 0)
    p_inf_real = core.publish_derived(
        "answers_inferred",
        [{"input_unit_ref": u2, "val": 99}],
        pin=pin,
        completed_source_refs=[u2],
    )
    assert (p_inf_real.published, p_inf_real.stale) == (1, 0)
    assert core.query_rows("SELECT val FROM answers_inferred") == [{"val": 99}]


def test_infer_duck_type_temporal_decimal_and_binary_dict_rows(tmp_path: Path) -> None:
    """add_table/write_keyed dict rows infer DATE, TIMESTAMP, TIMESTAMPTZ, TIME, DECIMAL(38,10), BLOB, and DATE[]."""
    import datetime
    import decimal

    import laceleaf

    d1 = datetime.date(2025, 4, 1)
    d2 = datetime.date(2025, 4, 2)
    ts_naive = datetime.datetime(2025, 4, 1, 10, 30, 0)
    ts_utc = datetime.datetime(2025, 4, 1, 10, 30, 0, tzinfo=datetime.timezone.utc)
    tm = datetime.time(9, 15, 30)
    amt = decimal.Decimal("123.45")

    rows_in = [
        {
            "id": 1,
            "meeting_date": d1,
            "created_at": ts_naive,
            "decided_at": ts_utc,
            "start_time": tm,
            "amount": amt,
            "raw": b"abc",
            "dates": [d1, d2],
        },
        {
            "id": 2,
            "meeting_date": None,
            "created_at": None,
            "decided_at": None,
            "start_time": None,
            "amount": None,
            "raw": bytearray(b"xyz"),
            "dates": [d2],
        },
    ]

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("events", rows_in, key="id")
        with b.core._read_rev() as rev:
            schema = dict(rev.relations["events"].schema)
        assert schema == {
            "id": "BIGINT",
            "meeting_date": "DATE",
            "created_at": "TIMESTAMP",
            "decided_at": "TIMESTAMPTZ",
            "start_time": "TIME",
            "amount": "DECIMAL(38,10)",
            "raw": "BLOB",
            "dates": "DATE[]",
        }
        got = b["events"].order("id").rows()
        assert got[0]["meeting_date"] == d1
        assert got[0]["created_at"] == ts_naive
        assert got[0]["decided_at"].utctimetuple() == ts_utc.utctimetuple()
        assert got[0]["start_time"] == tm
        assert got[0]["amount"] == amt
        assert got[0]["raw"] == b"abc"
        assert got[0]["dates"] == [d1, d2]
        assert got[1]["raw"] == b"xyz"
        assert got[1]["meeting_date"] is None

        # Idempotent re-append does not bump unit_ref
        before_refs = [r["unit_ref"] for r in got]
        b.add_table("events", rows_in, key="id", mode="append")
        after_refs = [r["unit_ref"] for r in b["events"].order("id").rows()]
        assert after_refs == before_refs

        # Offset-aware datetime.time is rejected with type_mismatch on create and append (scalar and list)
        aware_tm = datetime.time(9, 30, 0, tzinfo=datetime.timezone(datetime.timedelta(hours=5, minutes=30)))
        with pytest.raises(LaceleafError) as exc_scalar_new:
            b.add_table("aware_scalar", [{"id": 1, "t": aware_tm}], key="id")
        assert exc_scalar_new.value.code == "type_mismatch"

        with pytest.raises(LaceleafError) as exc_list_new:
            b.add_table("aware_list", [{"id": 1, "ts": [tm, aware_tm]}], key="id")
        assert exc_list_new.value.code == "type_mismatch"

        # Appending offset-aware time into existing TIME and TIME[] columns is also rejected
        b.add_table("times_tbl", [{"id": 1, "t": tm, "ts": [tm]}], key="id")
        with pytest.raises(LaceleafError) as exc_scalar_app:
            b.add_table("times_tbl", [{"id": 2, "t": aware_tm, "ts": [tm]}], key="id", mode="append")
        assert exc_scalar_app.value.code == "type_mismatch"

        with pytest.raises(LaceleafError) as exc_list_app:
            b.add_table("times_tbl", [{"id": 2, "t": tm, "ts": [aware_tm]}], key="id", mode="append")
        assert exc_list_app.value.code == "type_mismatch"
        assert [r["id"] for r in b["times_tbl"].rows()] == [1]


def test_snapshot_revision_parity_corrupt_open_and_scratch_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Snapshots avoid revision double-bump, reject corrupt descriptors on open, and clean up per-handle scratch."""
    import sqlite3
    import tempfile

    import laceleaf

    root = tmp_path / "b"
    with laceleaf.open(root, create=True) as b:
        b.add_table("items", [{"id": 1, "val": "a"}], key="id")
        b.project("desk")
        b.snapshot("s1")
        rev_after_s1 = b.catalog.head_revision()
        listed = {s["name"]: s["revision"] for s in b.snapshots()}
        assert listed["s1"] == rev_after_s1
        # Idempotent repeat snapshot does not bump head revision
        b.snapshot("s1")
        assert b.catalog.head_revision() == rev_after_s1

        # Snapshot handle opens existing project read-only, refuses new project or files= change
        with laceleaf.open(root, snapshot="s1") as old:
            scratch = old._scratch_dir
            assert scratch is not None and scratch.is_dir()
            assert old.project("desk").name == "desk"
            with pytest.raises(LaceleafError) as exc_new:
                old.project("brand_new")
            assert exc_new.value.code == "read_only"
            with pytest.raises(LaceleafError) as exc_files:
                old.project("desk", files=None)
            assert exc_files.value.code == "read_only"
        assert not scratch.exists()

        # Failed snapshot open cleans up its scratch directory
        before = set(Path(tempfile.gettempdir()).glob("laceleaf-snapshot-*"))
        monkeypatch.setattr(core_bind, "bind_connection", lambda *a, **kw: (_ for _ in ()).throw(LaceleafError("invalid_sql", "boom")))
        with pytest.raises(LaceleafError):
            laceleaf.open(root, snapshot="s1")
        assert set(Path(tempfile.gettempdir()).glob("laceleaf-snapshot-*")) == before
        monkeypatch.undo()

        # Corrupt snapshot descriptors fail on open with internal_error, yet can still be dropped
        b.snapshot("bad")
        with sqlite3.connect(root / "catalog.sqlite3") as db:
            db.execute("UPDATE snapshots SET descriptors = '{not json' WHERE name = 'bad'")
            db.commit()
        with pytest.raises(LaceleafError) as exc_corrupt:
            laceleaf.open(root, snapshot="bad")
        assert exc_corrupt.value.code == "internal_error"
        b.drop_snapshot("bad")
        assert "bad" not in {s["name"] for s in b.snapshots()}


def test_recipe_held_stage_status_stale_cleanup_shared_plan_and_drop_journal(tmp_path: Path) -> None:
    """Held recipe stages report out_of_date with cur_runner overlay, retire stale companions, preserve cold handle order, and clean journals on drop."""
    import laceleaf

    fail_down = {"fail_id": None}

    def make_up(k: int):
        @laceleaf.tool(columns={"u": int}, name="up", version=k)
        def up(row):
            return {"u": row["x"] * k}
        return up

    @laceleaf.tool(columns={"w": int}, name="down")
    def down(row):
        if fail_down["fail_id"] == row["id"]:
            raise ValueError("boom")
        (rows,) = row.using.values()
        return {"w": rows[0]["u"]}

    root = tmp_path / "b"
    with laceleaf.open(root, create=True) as b:
        b.add_table("t1", [{"id": 1, "x": 1}, {"id": 2, "x": 2}, {"id": 3, "x": 3}], key="id")
        b.define("up", make_up(1), over="t1")
        b.define("down", down, over="t1", using="up")
        cold_cols = [(c, str(t)) for c, t in zip(b["down"].columns, b["down"].dtypes, strict=True)]
        b.refresh()
        hot_cols = [(c, str(t)) for c, t in zip(b["down"].columns, b["down"].dtypes, strict=True)]
        assert cold_cols == hot_cols
        old_up = b.plan()["up"].layer
        old_down = b.plan()["down"].layer

        # Upstream redefine + targeted refresh holds prior down as out_of_date
        b.define("up", make_up(2), over="t1")
        b.refresh("up")
        assert sorted(w for w, in b.sql("SELECT w FROM down").fetchall()) == [1, 2, 3]
        assert sorted(s for s, in b.sql("SELECT state FROM down_status").fetchall()) == ["out_of_date"] * 3

        # Partial failure on down keeps prior layer held and overlays failed unit on cur_runner
        fail_down["fail_id"] = 3
        b.refresh("down")
        assert sorted(w for w, in b.sql("SELECT w FROM down").fetchall()) == [1, 2, 3]
        err_rows = [(r[1], r[2]) for r in b.errors().fetchall() if r[0] == "down"]
        assert err_rows == [("t1:3.0", "out_of_date")]
        assert b.sql("SELECT last_attempt FROM down_status WHERE unit_ref = 't1:3.0'").fetchall() == [("failed",)]

        # Second upstream edit clears stale failed summary from abandoned attempt
        b.define("up", make_up(3), over="t1")
        b.refresh("up")
        assert sorted(s for s, in b.sql("SELECT state FROM down_status").fetchall()) == ["out_of_date"] * 3

        # Settled refresh replaces down and drops stale layers + their status companions
        fail_down["fail_id"] = None
        b.refresh("down")
        assert sorted(w for w, in b.sql("SELECT w FROM down").fetchall()) == [3, 6, 9]
        assert sorted(s for s, in b.sql("SELECT state FROM down_status").fetchall()) == ["done"] * 3
        with b.core._read_rev() as rev:
            for stale in (old_up, old_down, f"{old_up}_status", f"_status__{old_up}", f"{old_down}_status", f"_status__{old_down}"):
                assert stale not in rev.relations

        # Drop removes the layer's journal file
        @laceleaf.tool(columns={"v": int})
        def direct(row):
            return {"v": row["x"]}

        b.run(direct, over="t1", into="direct_layer")
        jpath = root / "journal" / "direct_layer.log"
        jpath.parent.mkdir(parents=True, exist_ok=True)
        jpath.write_text("leftover\n", encoding="utf-8")
        b.drop("direct_layer")
        assert not jpath.exists()

        # Shared-layer plan vs actual call delta for both reuse=True and reuse=False
        calls = {"n": 0}

        @laceleaf.tool(columns={"v": int}, name="shared_work")
        def shared_work(row):
            calls["n"] += 1
            return {"v": row["x"]}

        d, e = b.project("d"), b.project("e")
        d.define("sw", shared_work, over="t1")
        e.define("sw", shared_work, over="t1")
        plan_reuse = b.plan("d.sw", "e.sw", reuse=True)
        predicted_reuse = sum(s.to_run for s in plan_reuse.values())
        before = calls["n"]
        b.refresh("d.sw", "e.sw", reuse=True)
        assert predicted_reuse == 3
        assert calls["n"] - before == predicted_reuse

        plan_forced = b.plan("d.sw", "e.sw", reuse=False)
        assert list(plan_forced) == ["d.sw", "e.sw"]
        predicted_forced = sum(s.to_run for s in plan_forced.values())
        before = calls["n"]
        b.refresh("d.sw", "e.sw", reuse=False)
        assert predicted_forced == 6
        assert calls["n"] - before == predicted_forced


def test_publish_derived_keyed_multi_row_entity_stability(core_env) -> None:
    """publish_derived preserves keyed entity prefixes across top insertion, duplicates, nulls, and tombstones."""
    _, core, _ = core_env
    core.write_keyed("pages", [{"id": 1, "body": "v1"}, {"id": 2, "body": "p2"}], keys=["id"])
    refs_v1 = {r["id"]: r["unit_ref"] for r in core.query_rows("SELECT id, unit_ref FROM pages")}
    with core.catalog.read() as rev:
        pin1 = pin_inputs(rev, sources=["pages"])
    core.publish_derived(
        "items",
        [
            {"input_unit_ref": refs_v1[1], "key": "Alice", "label": "a1"},
            {"input_unit_ref": refs_v1[1], "key": "Bob", "label": "b1"},
            {"input_unit_ref": refs_v1[1], "key": "Alice", "label": "a2"},
            {"input_unit_ref": refs_v1[1], "key": None, "label": "n1"},
            {"input_unit_ref": refs_v1[2], "key": "Alice", "label": "p2_a1"},
        ],
        pin=pin1,
        completed_source_refs=[refs_v1[1], refs_v1[2]],
    )
    rows_v1 = {r["label"]: r["unit_ref"] for r in core.query_rows("SELECT label, unit_ref FROM items")}
    assert rows_v1["a1"] != rows_v1["a2"]
    assert rows_v1["a1"].split(".")[0] != rows_v1["p2_a1"].split(".")[0]

    # Amend page 1 and insert a new row at index 0; duplicate keys and order stay stable, null gets fresh ID.
    core.write_keyed("pages", [{"id": 1, "body": "v2"}, {"id": 2, "body": "p2"}], keys=["id"])
    refs_v2 = {r["id"]: r["unit_ref"] for r in core.query_rows("SELECT id, unit_ref FROM pages")}
    assert refs_v2[1] != refs_v1[1] and refs_v2[2] == refs_v1[2]
    with core.catalog.read() as rev:
        pin2 = pin_inputs(rev, sources=["pages"])
    core.publish_derived(
        "items",
        [
            {"input_unit_ref": refs_v2[1], "key": "Zara", "label": "z1"},
            {"input_unit_ref": refs_v2[1], "key": "Alice", "label": "a1"},
            {"input_unit_ref": refs_v2[1], "key": "Bob", "label": "b1"},
            {"input_unit_ref": refs_v2[1], "key": "Alice", "label": "a2"},
            {"input_unit_ref": refs_v2[1], "key": None, "label": "n1"},
        ],
        pin=pin2,
        completed_source_refs=[refs_v2[1]],
    )
    rows_v2 = {r["label"]: r["unit_ref"] for r in core.query_rows("SELECT label, unit_ref FROM items")}
    for lbl in ("a1", "b1", "a2"):
        assert rows_v2[lbl].rsplit(".", 1)[0] == rows_v1[lbl].rsplit(".", 1)[0]
        assert int(rows_v2[lbl].rsplit(".", 1)[1]) > int(rows_v1[lbl].rsplit(".", 1)[1])
    assert rows_v2["z1"].endswith(".0")
    assert rows_v2["z1"].rsplit(".", 1)[0] not in {v.rsplit(".", 1)[0] for v in rows_v1.values()}
    assert rows_v2["n1"].endswith(".0")
    assert rows_v2["n1"].rsplit(".", 1)[0] != rows_v1["n1"].rsplit(".", 1)[0]
    assert rows_v2["p2_a1"] == rows_v1["p2_a1"]

    # Snapshot + edit + restore + different edit preserves entity without reusing a previously issued version.
    core.snapshot("before_branch")
    core.write_keyed("pages", [{"id": 1, "body": "branch_a"}, {"id": 2, "body": "p2"}], keys=["id"])
    refs_a = {r["id"]: r["unit_ref"] for r in core.query_rows("SELECT id, unit_ref FROM pages")}
    with core.catalog.read() as rev:
        pin_a = pin_inputs(rev, sources=["pages"])
    core.publish_derived(
        "items",
        [{"input_unit_ref": refs_a[1], "key": "Alice", "label": "branch_a"}],
        pin=pin_a,
        completed_source_refs=[refs_a[1]],
    )
    ref_branch_a = core.query_rows("SELECT unit_ref FROM items WHERE label = 'branch_a'")[0]["unit_ref"]
    assert ref_branch_a.rsplit(".", 1)[0] == rows_v2["a1"].rsplit(".", 1)[0]
    assert ref_branch_a != rows_v2["a1"]

    core.restore("before_branch")
    core.write_keyed("pages", [{"id": 1, "body": "branch_b"}, {"id": 2, "body": "p2"}], keys=["id"])
    refs_b = {r["id"]: r["unit_ref"] for r in core.query_rows("SELECT id, unit_ref FROM pages")}
    with core.catalog.read() as rev:
        pin_b = pin_inputs(rev, sources=["pages"])
    core.publish_derived(
        "items",
        [{"input_unit_ref": refs_b[1], "key": "Alice", "label": "branch_b"}],
        pin=pin_b,
        completed_source_refs=[refs_b[1]],
    )
    ref_branch_b = core.query_rows("SELECT unit_ref FROM items WHERE label = 'branch_b'")[0]["unit_ref"]
    assert ref_branch_b.rsplit(".", 1)[0] == rows_v2["a1"].rsplit(".", 1)[0]
    assert ref_branch_b != ref_branch_a and ref_branch_b != rows_v2["a1"]

    # Clearing page 1 with a tombstone resets prior keyed state so a later re-emission allocates fresh IDs.
    with core.catalog.read() as rev:
        pin3 = pin_inputs(rev, sources=["pages"])
    core.publish_derived("items", [], pin=pin3, completed_source_refs=[refs_b[1]])
    core.write_keyed("pages", [{"id": 1, "body": "v3"}, {"id": 2, "body": "p2"}], keys=["id"])
    refs_v3 = {r["id"]: r["unit_ref"] for r in core.query_rows("SELECT id, unit_ref FROM pages")}
    with core.catalog.read() as rev:
        pin4 = pin_inputs(rev, sources=["pages"])
    core.publish_derived(
        "items",
        [{"input_unit_ref": refs_v3[1], "key": "Alice", "label": "a1"}],
        pin=pin4,
        completed_source_refs=[refs_v3[1]],
    )
    rows_v3 = {r["label"]: r["unit_ref"] for r in core.query_rows("SELECT label, unit_ref FROM items")}
    assert rows_v3["a1"].endswith(".0")
    assert rows_v3["a1"].rsplit(".", 1)[0] != rows_v2["a1"].rsplit(".", 1)[0]

    # Duplicate keys (>10 slots) preserve exact emission order even when user data has a `file_row_number` column.
    with core.catalog.read() as rev:
        pin_dup1 = pin_inputs(rev, sources=["pages"])
    core.publish_derived(
        "lines",
        [
            {"input_unit_ref": refs_v3[1], "key": "dup", "file_row_number": i, "slot_idx": i}
            for i in range(12)
        ],
        pin=pin_dup1,
        completed_source_refs=[refs_v3[1]],
    )
    first_order = {
        r["slot_idx"]: r["unit_ref"].rsplit(".", 1)[0]
        for r in core.query_rows("SELECT slot_idx, unit_ref FROM lines")
    }
    assert len(set(first_order.values())) == 12

    core.write_keyed("pages", [{"id": 1, "body": "v4"}, {"id": 2, "body": "p2"}], keys=["id"])
    refs_v4 = {r["id"]: r["unit_ref"] for r in core.query_rows("SELECT id, unit_ref FROM pages")}
    with core.catalog.read() as rev:
        pin_dup2 = pin_inputs(rev, sources=["pages"])
    core.publish_derived(
        "lines",
        [
            {"input_unit_ref": refs_v4[1], "key": "dup", "file_row_number": i, "slot_idx": i}
            for i in range(12)
        ],
        pin=pin_dup2,
        completed_source_refs=[refs_v4[1]],
    )
    second_order = {
        r["slot_idx"]: r["unit_ref"].rsplit(".", 1)[0]
        for r in core.query_rows("SELECT slot_idx, unit_ref FROM lines")
    }
    assert second_order == first_order


def test_recipe_status_left_selection_staleness_and_refresh_drop(tmp_path: Path) -> None:
    """SQL-backed non-grouped recipe status marks units leaving live selection out_of_date and drops them on refresh."""
    import laceleaf

    @laceleaf.tool(columns={"sig": str})
    def extract_sig(row: laceleaf.Row) -> list[dict[str, Any]]:
        if row["body"] == "empty":
            return []
        return [{"sig": f"s:{row['body']}"}]

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table(
            "docs",
            [
                {"id": 1, "body": "a", "keep": 1},
                {"id": 2, "body": "b", "keep": 1},
                {"id": 3, "body": "empty", "keep": 1},
            ],
            key="id",
        )
        b.save_view("active_docs", "SELECT * FROM docs WHERE keep = 1")
        desk = b.project("desk")
        desk.define("signals", extract_sig, over="active_docs")
        b.refresh("desk.signals")

        initial = {u.rsplit(".", 1)[0]: (st, att) for u, st, att in b.sql("SELECT unit_ref, state, last_attempt FROM desk.signals_status").fetchall()}
        assert initial == {
            "docs:1": ("done", "done"),
            "docs:2": ("done", "done"),
            "docs:3": ("nothing_found", "nothing_found"),
        }

        # Edit id=1 (.0 -> .1) and narrow active_docs to drop id=2 and id=3 without editing them.
        b.add_table(
            "docs",
            [
                {"id": 1, "body": "a_edited", "keep": 1},
                {"id": 2, "body": "b", "keep": 1},
                {"id": 3, "body": "empty", "keep": 1},
            ],
            key="id",
        )
        b.save_view("active_docs", "SELECT * FROM docs WHERE id = 1")

        after_narrow = {
            u.rsplit(".", 1)[0]: (u, st, att)
            for u, st, att in b.sql("SELECT unit_ref, state, last_attempt FROM desk.signals_status").fetchall()
        }
        assert after_narrow["docs:1"][0].endswith(".1") and after_narrow["docs:1"][1:] == ("out_of_date", None)
        assert after_narrow["docs:2"][0].endswith(".0") and after_narrow["docs:2"][1:] == ("out_of_date", "done")
        assert after_narrow["docs:3"][0].endswith(".0") and after_narrow["docs:3"][1:] == ("out_of_date", "nothing_found")

        # Refresh drops docs:2 and docs:3; re-adding docs:3, refreshing, then narrowing keeps only docs:1 & docs:3.
        b.refresh("desk.signals")
        assert {
            u.rsplit(".", 1)[0]: st
            for u, st in b.sql("SELECT unit_ref, state FROM desk.signals_status").fetchall()
        } == {"docs:1": "done"}

        b.save_view("active_docs", "SELECT * FROM docs WHERE id IN (1, 3)")
        b.refresh("desk.signals")
        b.save_view("active_docs", "SELECT * FROM docs WHERE id = 1")
        assert {
            u.rsplit(".", 1)[0]: (st, att)
            for u, st, att in b.sql("SELECT unit_ref, state, last_attempt FROM desk.signals_status").fetchall()
        } == {"docs:1": ("done", "done"), "docs:3": ("out_of_date", "nothing_found")}


def test_all_null_dict_column_preserves_sql_null_union_and_promotes_on_typed_append(core_env) -> None:
    """All-null dict columns store SQL NULL / Arrow pa.null(), keep numeric types across UNION ALL, and promote cleanly."""
    import pyarrow as pa

    cat, core, root = core_env
    core.write_keyed(
        "mentions_pdf",
        [{"id": "p1", "occurred_at": None, "note": None}],
        keys=["id"],
    )
    with cat.read() as rev:
        pdf_desc = rev.relations["mentions_pdf"]
        assert dict(pdf_desc.schema) == {"id": "VARCHAR", "occurred_at": '"NULL"', "note": '"NULL"'}
        pq_schema = pq.read_schema(root / "data" / pdf_desc.parts[0])
        assert pq_schema.field("occurred_at").type == pa.null()
        assert pq_schema.field("note").type == pa.null()

    # Dependent view over the all-null table plus a UNION ALL with a DOUBLE column preserves DOUBLE.
    core.save_view("pdf_view", "SELECT id, occurred_at, note FROM mentions_pdf")
    core.write_keyed(
        "mentions_video",
        [{"id": "v1", "occurred_at": 3762.1, "note": "clip"}],
        keys=["id"],
    )
    core.save_view(
        "mentions",
        "SELECT id, occurred_at FROM mentions_pdf UNION ALL SELECT id, occurred_at FROM mentions_video",
    )
    with cat.read() as rev:
        assert dict(rev.relations["mentions"].schema) == {"id": "VARCHAR", "occurred_at": "DOUBLE"}
    unioned = core.query_rows("SELECT id, occurred_at FROM mentions ORDER BY id")
    assert unioned == [{"id": "p1", "occurred_at": None}, {"id": "v1", "occurred_at": 3762.1}]
    assert isinstance(unioned[1]["occurred_at"], float)

    # Subsequent typed appends promote "NULL" -> DOUBLE and "NULL" -> VARCHAR cleanly, refreshing dependent view schema.
    core.write_keyed("mentions_pdf", [{"id": "p2", "occurred_at": 3.5, "note": None}], keys=["id"])
    with cat.read() as rev:
        assert dict(rev.relations["mentions_pdf"].schema) == {"id": "VARCHAR", "occurred_at": "DOUBLE", "note": '"NULL"'}
        assert dict(rev.relations["pdf_view"].schema) == {"id": "VARCHAR", "occurred_at": "DOUBLE", "note": '"NULL"'}

    core.write_keyed("mentions_pdf", [{"id": "p3", "occurred_at": None, "note": "hi"}], keys=["id"])
    with cat.read() as rev:
        assert dict(rev.relations["mentions_pdf"].schema) == {"id": "VARCHAR", "occurred_at": "DOUBLE", "note": "VARCHAR"}
        assert dict(rev.relations["pdf_view"].schema) == {"id": "VARCHAR", "occurred_at": "DOUBLE", "note": "VARCHAR"}
    got_pdf = core.query_rows("SELECT id, occurred_at, note FROM mentions_pdf ORDER BY id")
    assert got_pdf == [
        {"id": "p1", "occurred_at": None, "note": None},
        {"id": "p2", "occurred_at": 3.5, "note": None},
        {"id": "p3", "occurred_at": None, "note": "hi"},
    ]
    assert isinstance(got_pdf[1]["occurred_at"], float)

    # Once promoted to DOUBLE, incompatible values are rejected with type_mismatch.
    with pytest.raises(LaceleafError) as exc_mm:
        core.write_keyed("mentions_pdf", [{"id": "p4", "occurred_at": "bad", "note": "x"}], keys=["id"])
    assert exc_mm.value.code == "type_mismatch"

    # Explicit extra_schema still wins on all-null rows (does not downgrade to "NULL").
    core.write_keyed("explicit_null", [{"id": "e1", "score": None}], keys=["id"], extra_schema={"score": "DOUBLE"})
    with cat.read() as rev:
        assert dict(rev.relations["explicit_null"].schema) == {"id": "VARCHAR", "score": "DOUBLE"}


def test_bucket_add_table_all_null_union_and_derived_file_scan_order(tmp_path: Path) -> None:
    """Bucket.add_table all-null dict column keeps DOUBLE across UNION ALL, and file-carrying derived layers preserve row order."""
    import laceleaf

    src_a = tmp_path / "a.txt"
    src_b = tmp_path / "b.txt"
    src_a.write_text("alpha", encoding="utf-8")
    src_b.write_text("beta", encoding="utf-8")

    @laceleaf.tool(columns={"seg": int, "t0": float})
    def emit_segs(f: laceleaf.File) -> list[dict[str, Any]]:
        if f.file != "a.txt":
            return []
        return [{"seg": i, "t0": float(i * 100)} for i in range(1, 9)]

    @laceleaf.tool(columns={"occurred_at": float})
    def emit_hits(seg: laceleaf.Row) -> list[dict[str, Any]]:
        return [{"occurred_at": float(seg["t0"])}] if seg["seg"] in (1, 3, 8) else []

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_files("files", [src_a, src_b])
        b.run(emit_segs, over=b["files"], into="segs")
        b.run(emit_hits, over=b["segs"], into="hits")
        assert [r["seg"] for r in b["segs"].rows()] == list(range(1, 9))
        assert [r["occurred_at"] for r in b["hits"].rows()] == [100.0, 300.0, 800.0]

        b.add_table("pdf_hits", [{"id": "p1", "occurred_at": None}], key="id")
        b.save_view(
            "all_hits",
            "SELECT occurred_at FROM pdf_hits UNION ALL SELECT occurred_at FROM hits",
        )
        vals = [r["occurred_at"] for r in b["all_hits"].rows()]
        assert vals == [None, 100.0, 300.0, 800.0]
        assert all(isinstance(v, float) for v in vals[1:])

        b.add_table("pdf_hits", [{"id": "p2", "occurred_at": 42.5}], key="id", mode="append")
        assert b["pdf_hits"].order("id").rows()[1]["occurred_at"] == pytest.approx(42.5)


def test_csv_append_to_all_null_column_infers_numeric_and_honors_explicit_types(tmp_path: Path) -> None:
    """CSV append to a provisional all-null column infers DOUBLE, while explicit types= and concrete existing types win."""
    import laceleaf

    csv_path = tmp_path / "more.csv"
    csv_path.write_text("id,x\n2,3.5\n", encoding="utf-8")

    with laceleaf.open(tmp_path / "b", create=True) as b:
        # 1. Default infer_types infers DOUBLE on provisional "NULL" column.
        b.add_table("t", [{"id": 1, "x": None}], key="id")
        b.add_table("t", csv_path, key="id")
        desc = {c: t for c, t, *_ in b.sql("DESCRIBE t").fetchall()}
        assert desc["x"] == "DOUBLE"
        assert b.sql("SELECT id, x FROM t ORDER BY id").fetchall() == [(1, None), (2, 3.5)]

        # 2. Explicit types={"x": str} wins over CSV numeric inference.
        b.add_table("t_str", [{"id": 1, "x": None}], key="id")
        b.add_table("t_str", csv_path, key="id", types={"x": str})
        desc_str = {c: t for c, t, *_ in b.sql("DESCRIBE t_str").fetchall()}
        assert desc_str["x"] == "VARCHAR"
        assert b.sql("SELECT id, x FROM t_str ORDER BY id").fetchall() == [(1, None), (2, "3.5")]

        # 3. Explicit SQL string types={"x": "DOUBLE"} promotes cleanly.
        b.add_table("t_dbl", [{"id": 1, "x": None}], key="id")
        b.add_table("t_dbl", csv_path, key="id", types={"x": "DOUBLE"})
        desc_dbl = {c: t for c, t, *_ in b.sql("DESCRIBE t_dbl").fetchall()}
        assert desc_dbl["x"] == "DOUBLE"
        assert b.sql("SELECT id, x FROM t_dbl ORDER BY id").fetchall() == [(1, None), (2, 3.5)]

        # 4. Existing concrete VARCHAR type is still preserved on CSV append.
        b.add_table("t_existing_str", [{"id": 1, "x": "abc"}], key="id")
        b.add_table("t_existing_str", csv_path, key="id")
        desc_ex = {c: t for c, t, *_ in b.sql("DESCRIBE t_existing_str").fetchall()}
        assert desc_ex["x"] == "VARCHAR"
        assert b.sql("SELECT id, x FROM t_existing_str ORDER BY id").fetchall() == [(1, "abc"), (2, "3.5")]


def test_transitive_identity_tracks_citation_feeders_and_ignores_unrelated_and_downstream(core_env) -> None:
    """Views reading `citations` change identity on citation-feeder edits, stay invariant to unrelated/downstream tables."""
    from laceleaf import citations
    from laceleaf.core.engine import _transitive_identity

    cat, core, _ = core_env

    # Save views over `citations` before `_laceleaf_citations` exists (`dependencies == ()`, `uses_citations == True`).
    core.save_view("current_quotes", "SELECT cite, quote FROM citations")
    core.save_view("quotes_top", "SELECT cite, quote FROM current_quotes")
    core.write_keyed("unrelated", [{"id": 1, "v": "a"}], keys=["id"])
    core.save_view("plain_view", "SELECT id, v FROM unrelated")

    with cat.read() as r0:
        assert r0.relations["current_quotes"].dependencies == ()
        assert r0.relations["current_quotes"].meta.get("uses_citations") is True
        id_cq_0 = _transitive_identity(r0.relations, "current_quotes")
        id_top_0 = _transitive_identity(r0.relations, "quotes_top")
        id_plain_0 = _transitive_identity(r0.relations, "plain_view")

    # Editing an unrelated non-citation table does not change citation-view identities.
    core.write_keyed("unrelated", [{"id": 1, "v": "b"}], keys=["id"])
    with cat.read() as r1:
        assert _transitive_identity(r1.relations, "current_quotes") == id_cq_0
        assert _transitive_identity(r1.relations, "quotes_top") == id_top_0
        assert _transitive_identity(r1.relations, "plain_view") != id_plain_0
        id_plain_1 = _transitive_identity(r1.relations, "plain_view")

    # Adding a citing derived layer changes both `current_quotes` and `quotes_top`, not `plain_view`.
    core.write_keyed("notes", [{"id": 1, "body": "Example quote"}], keys=["id"])
    note_ref = core.query_rows("SELECT unit_ref FROM notes")[0]["unit_ref"]
    c_note = citations.cite(core, note_ref, "Example", field="body")
    with cat.read() as r_pin:
        pin_src = pin_inputs(r_pin, sources=["notes"])
    core.publish_derived(
        "source_notes",
        [{"input_unit_ref": note_ref, "n": 1, "cite": c_note}],
        pin=pin_src,
        cite_columns=["cite"],
    )
    with cat.read() as r2:
        id_cq_2 = _transitive_identity(r2.relations, "current_quotes")
        id_top_2 = _transitive_identity(r2.relations, "quotes_top")
        assert id_cq_2 != id_cq_0
        assert id_top_2 != id_top_0
        assert _transitive_identity(r2.relations, "plain_view") == id_plain_1

    # Publishing a downstream layer referencing `current_quotes` (even with default `cite_columns=("cite",)`)
    # does NOT self-invalidate `current_quotes` or `quotes_top`.
    core.write_keyed("dashboard", [{"id": 1}], keys=["id"])
    dash_ref = core.query_rows("SELECT unit_ref FROM dashboard")[0]["unit_ref"]
    with cat.read() as r_dash:
        assert _transitive_identity(r_dash.relations, "current_quotes") == id_cq_2
        pin_counts = pin_inputs(r_dash, sources=["dashboard"], references=["current_quotes"])
    pub_ok = core.publish_derived(
        "counts",
        [{"input_unit_ref": dash_ref, "n": 1, "cite": None}],
        pin=pin_counts,
        cite_columns=["cite"],
    )
    assert (pub_ok.published, pub_ok.stale) == (1, 0)
    with cat.read() as r3:
        assert _transitive_identity(r3.relations, "current_quotes") == id_cq_2
        assert _transitive_identity(r3.relations, "quotes_top") == id_top_2
        pin_before_del = pin_inputs(r3, sources=["dashboard"], references=["current_quotes"])

    # Deleting the cited row in `notes` changes both view identities and makes an older pin stale.
    core.delete_rows("notes", keys=[1])
    with cat.read() as r4:
        id_cq_4 = _transitive_identity(r4.relations, "current_quotes")
        id_top_4 = _transitive_identity(r4.relations, "quotes_top")
        assert id_cq_4 != id_cq_2
        assert id_top_4 != id_top_2
    pub_stale = core.publish_derived(
        "counts",
        [{"input_unit_ref": dash_ref, "n": 1, "cite": None}],
        pin=pin_before_del,
        cite_columns=["cite"],
    )
    assert (pub_stale.published, pub_stale.stale) == (0, 1)

    # Keyed table with `cite_columns` (no `dependencies` edge) also tracks its cited target relation.
    core.write_keyed("manual_notes", [{"id": 1, "body": "Manual evidence"}], keys=["id"])
    mn_ref = core.query_rows("SELECT unit_ref FROM manual_notes")[0]["unit_ref"]
    c_manual = citations.cite(core, mn_ref, "Manual", field="body")
    core.write_keyed("manual_cites", [{"id": 1, "cite": c_manual}], keys=["id"], cite_columns=["cite"])
    with cat.read() as r5:
        id_cq_5 = _transitive_identity(r5.relations, "current_quotes")
        assert id_cq_5 != id_cq_4

    core.write_keyed("unrelated", [{"id": 2, "v": "c"}], keys=["id"])
    with cat.read() as r6:
        assert _transitive_identity(r6.relations, "current_quotes") == id_cq_5

    core.delete_rows("manual_notes", keys=[1])
    with cat.read() as r7:
        assert _transitive_identity(r7.relations, "current_quotes") != id_cq_5


def test_downstream_non_null_citation_over_citations_view_keeps_warm_reuse(tmp_path: Path) -> None:
    """A downstream layer emitting a non-null citation while referencing a `citations` view must not self-invalidate."""
    import laceleaf

    calls = 0

    @laceleaf.tool(columns={"n": int})
    def count_quotes(row):
        nonlocal calls
        calls += 1
        n = int(row.reference["current_quotes"].count("*").fetchone()[0])
        return {"n": n, "cite": row.cite(field="value")}

    with laceleaf.open(tmp_path / "b_cite_downstream", create=True) as b:
        b.add_table("dashboard", [{"id": 1, "value": "summary row"}], key="id")
        b.save_view("current_quotes", "SELECT cite, quote FROM citations")

        # 1. Fresh bucket (0 upstream citations): downstream emits non-null cite -> must stay done & reuse on repeat.
        s1 = b["dashboard"].run(count_quotes, into="reviews", reference="current_quotes", strict=True).summary
        assert (s1.processed, s1.reused, calls) == (1, 0, 1)
        assert b.sql("SELECT n FROM reviews").fetchall() == [(0,)]
        assert b.sql("SELECT state FROM reviews_status").fetchall() == [("done",)]

        s2 = b["dashboard"].run(count_quotes, into="reviews", reference="current_quotes", strict=True).summary
        assert (s2.processed, s2.reused, calls) == (0, 1, 1)
        assert b.sql("SELECT n FROM reviews").fetchall() == [(0,)]

        # 2. Adding an upstream citing layer invalidates current_quotes -> reviews_status becomes out_of_date & reruns to 1.
        b.add_table("notes", [{"id": 1, "body": "Alpha evidence"}], key="id")

        @laceleaf.tool(columns={"tag": str})
        def tag_note(row):
            return {"tag": "ok", "cite": row.cite("Alpha", field="body")}

        b["notes"].run(tag_note, into="tagged", strict=True)
        assert b.sql("SELECT state FROM reviews_status").fetchall() == [("out_of_date",)]

        s3 = b["dashboard"].run(count_quotes, into="reviews", reference="current_quotes", strict=True).summary
        assert (s3.processed, s3.reused, calls) == (1, 0, 2)
        assert b.sql("SELECT n FROM reviews").fetchall() == [(1,)]
        assert b.sql("SELECT state FROM reviews_status").fetchall() == [("done",)]

        # Repeat with non-empty upstream citations also reuses warmly.
        s4 = b["dashboard"].run(count_quotes, into="reviews", reference="current_quotes", strict=True).summary
        assert (s4.processed, s4.reused, calls) == (0, 1, 2)

        # 3. Deleting the cited upstream note invalidates current_quotes -> out_of_date & reruns back to 0.
        b.add_table("notes", [], key="id", mode="replace")
        assert b.sql("SELECT state FROM reviews_status").fetchall() == [("out_of_date",)]
        s5 = b["dashboard"].run(count_quotes, into="reviews", reference="current_quotes", strict=True).summary
        assert (s5.processed, s5.reused, calls) == (1, 0, 3)
        assert b.sql("SELECT n FROM reviews").fetchall() == [(0,)]
        assert b.sql("SELECT state FROM reviews_status").fetchall() == [("done",)]


def test_warm_saved_view_sql_latency_and_concurrent_shared_bucket_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Warm saved-view b.sql() reuses the bound DuckDB handle (<15ms median) and handles 8-thread concurrent reads."""
    import time
    from concurrent.futures import ThreadPoolExecutor

    from conftest import make_pdf

    import laceleaf

    drop = tmp_path / "drop"
    drop.mkdir()
    for i in range(6):
        make_pdf(drop / f"filing_{i}.pdf", [f"Filing {i} Page {p} Northstar Water Alliance" for p in range(1, 3)])

    bucket_dir = tmp_path / "interactive_bucket"

    @laceleaf.tool(columns={"text": str})
    def read_page(page: laceleaf.Page):
        return {"text": page.text(), "cite": page.cite()}

    @laceleaf.tool(columns={"entity": str})
    def find_ent(row: laceleaf.Row):
        return {"entity": "Northstar", "cite": row.cite("Northstar", field="text")}

    with laceleaf.open(bucket_dir, create=True) as b:
        b.sync_folder("docs", drop)
        b.pages("docs").run(read_page, into="pdf_pages")
        b["pdf_pages"].run(find_ent, into="pdf_entities")

        view_sql = (
            "SELECT e.unit_ref, e.entity, p.file, p.page, p.text, e.cite "
            "FROM pdf_entities e JOIN pdf_pages p ON e.input_unit_ref = p.unit_ref"
        )
        b.save_view("entities_view", view_sql)
        rev_before = b.catalog.head_revision()
        b.save_view("entities_view", view_sql)
        assert b.catalog.head_revision() == rev_before

        b.save_view("entities_view", view_sql + " WHERE p.page >= 1")
        assert b.catalog.head_revision() == rev_before + 1

    with laceleaf.open(bucket_dir) as b2:
        t_cold0 = time.perf_counter()
        first_rows = b2.sql("SELECT * FROM entities_view WHERE contains(text, ?)", ["Northstar"]).fetchall()
        cold_ms = (time.perf_counter() - t_cold0) * 1000.0
        assert len(first_rows) == 12

        # Warm queries at unchanged revision must reuse _warm_conn with zero bind_connection() calls.
        rebind_calls = 0
        orig_bind = core_bind.bind_connection

        def _counting_bind(*args, **kwargs):
            nonlocal rebind_calls
            rebind_calls += 1
            return orig_bind(*args, **kwargs)

        monkeypatch.setattr(core_bind, "bind_connection", _counting_bind)

        warm_times: list[float] = []
        for _ in range(15):
            t0 = time.perf_counter()
            rows = b2.sql("SELECT * FROM entities_view WHERE contains(text, ?)", ["Northstar"]).fetchall()
            warm_times.append((time.perf_counter() - t0) * 1000.0)
            assert len(rows) == 12
        warm_median_ms = sorted(warm_times)[len(warm_times) // 2]
        assert rebind_calls == 0
        assert warm_median_ms < 15.0, f"warm view read too slow: {warm_median_ms:.2f}ms (cold={cold_ms:.2f}ms)"

        # Restore original bind before concurrent read/file_path (which bind locally inside citations / file_sources).
        monkeypatch.setattr(core_bind, "bind_connection", orig_bind)

        sample_cite = first_rows[0][5]
        sample_file_ref = b2.sql("SELECT unit_ref FROM docs LIMIT 1").fetchone()[0]

        def _worker(idx: int) -> tuple[int, str, bool]:
            res_rows = b2.sql("SELECT count(*) FROM entities_view WHERE page = ?", [1 + (idx % 2)]).fetchall()
            cited = b2.read(sample_cite)
            blob = b2.file_path(sample_file_ref)
            return int(res_rows[0][0]), cited.quote or "", blob.is_file()

        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(_worker, range(32)))
        assert len(results) == 32
        assert all(cnt == 6 and quote == "Northstar" and ok for cnt, quote, ok in results)


def test_warm_sql_handle_gc_reclaims_unheld_and_preserves_held_relation_pin(tmp_path: Path) -> None:
    """b.sql() + b.drop_files() + b.gc() reclaims blobs/PNGs when no Relation is held, while holding rel keeps its pin."""
    import gc

    from conftest import make_pdf

    import laceleaf

    root = tmp_path / "warm_sql_gc"
    gone_pdf = make_pdf(tmp_path / "gone.pdf", ["Gone page 1", "Gone page 2"])
    keep_pdf = make_pdf(tmp_path / "keep.pdf", ["Keep page 1"])
    pinned_pdf = make_pdf(tmp_path / "pinned.pdf", ["Pinned page 1"])

    with laceleaf.open(root, create=True) as b:
        b.add_files("docs", {"gone.pdf": gone_pdf, "keep.pdf": keep_pdf})
        rows = {r["file"]: r for r in b["docs"].rows()}
        gone_blob = root / "blobs" / rows["gone.pdf"]["blob"]
        keep_blob = root / "blobs" / rows["keep.pdf"]["blob"]
        gone_pngs = [b.render_page(rows["gone.pdf"]["unit_ref"], dpi=50, page=p) for p in (1, 2)]
        keep_png = b.render_page(rows["keep.pdf"]["unit_ref"], dpi=50, page=1)

        # Warm SQL and _queries reads with no Relation retained must not pin blobs across drop_files + gc.
        assert sorted(r[0] for r in b.sql("SELECT file FROM docs").fetchall()) == ["gone.pdf", "keep.pdf"]
        assert b._queries.sql("SELECT count(*) FROM docs").fetchall() == [(2,)]

        b.drop_files("docs", ["gone.pdf"])
        gc.collect()
        assert len(b._live_handles) == 0
        summary = b.gc()
        assert summary.blobs == 1
        assert summary.pages == 2
        assert not gone_blob.exists()
        assert not any(p.exists() for p in gone_pngs)
        assert keep_blob.is_file() and keep_png.is_file()
        assert list((root / "pins").iterdir()) == []

        # Holding a lazy Relation across drop_files + gc MUST keep its pin, blob, and cached PNG alive.
        b.add_files("docs", {"pinned.pdf": pinned_pdf})
        rows2 = {r["file"]: r for r in b["docs"].rows()}
        pinned_blob = root / "blobs" / rows2["pinned.pdf"]["blob"]
        pinned_png = b.render_page(rows2["pinned.pdf"]["unit_ref"], dpi=50, page=1)

        held_rel = b.sql("SELECT file FROM docs ORDER BY file")
        b.drop_files("docs", ["pinned.pdf"])
        gc_pinned = b.gc()
        assert gc_pinned.blobs == 0 and gc_pinned.pages == 0
        assert pinned_blob.is_file() and pinned_png.is_file()
        assert held_rel.fetchall() == [("keep.pdf",), ("pinned.pdf",)]

        # Releasing held_rel frees the pin so gc() reclaims pinned.pdf's blob and cached PNG immediately.
        del held_rel
        gc.collect()
        assert len(b._live_handles) == 0
        gc_after = b.gc()
        assert gc_after.blobs == 1 and gc_after.pages == 1
        assert not pinned_blob.exists() and not pinned_png.exists()
        assert keep_blob.is_file() and keep_png.is_file()


def test_warm_sql_materialization_respects_in_memory_table_budget(tmp_path: Path) -> None:
    """Highly compressible or dictionary-encoded Parquet tables expanding past 16 MiB stay views."""
    import pyarrow as pa

    import laceleaf

    dict_dir = tmp_path / "dict_budget_bucket"
    dict_rows = 10_000
    dict_tbl = pa.table({
        "k": pa.array(range(dict_rows)),
        "txt": pa.array([str(i % 8).zfill(6) + "a" * 3500 for i in range(dict_rows)]),
    })
    with laceleaf.open(dict_dir, create=True) as b:
        b.add_table("longtexts", dict_tbl, key="k")

    with laceleaf.open(dict_dir) as b2:
        assert b2.sql("SELECT count(*) FROM longtexts").fetchone() == (dict_rows,)
        assert b2._warm_conn is not None and b2._warm_conn.con is not None
        mem_row = b2._warm_conn.con.execute(
            "SELECT coalesce(sum(memory_usage_bytes), 0) FROM duckdb_memory() WHERE tag = 'IN_MEMORY_TABLE'"
        ).fetchone()
        assert mem_row is not None
        assert int(mem_row[0]) <= 16 * 1024 * 1024


def test_extract_sql_dependencies_warm_cache_invalidation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Warm incremental stub connection and LRU cache invalidate on schema, view, drop, shadow, citations, and uncommitted tx."""
    from dataclasses import replace

    from laceleaf.core.engine import Core
    from laceleaf.storage.sqlite import SQLiteCatalog

    root = tmp_path / "dep_cache"
    cat = SQLiteCatalog(root)
    core = Core(cat, root)
    probes = {"n": 0}
    orig_probe = core_dep_cache.probe_sql_dependencies

    def _counting_probe(*args: Any, **kwargs: Any) -> Any:
        probes["n"] += 1
        return orig_probe(*args, **kwargs)

    monkeypatch.setattr(core_dep_cache, "probe_sql_dependencies", _counting_probe)
    try:
        core.write_keyed("items", [{"id": 1, "note": None}], keys=["id"])
        with cat.read() as rev:
            r1 = extract_sql_dependencies(core, rev, "SELECT * FROM items")
            assert probes["n"] == 1
            r2 = extract_sql_dependencies(core, rev, "SELECT * FROM items")
            assert probes["n"] == 1  # LRU cache hit
            assert r2 == r1
            assert dict(r1[4])["note"] == '"NULL"'

        # Schema change ("NULL" -> VARCHAR) invalidates cache
        core.write_keyed("items", [{"id": 2, "note": "hello"}], keys=["id"], mode="append")
        with cat.read() as rev:
            r3 = extract_sql_dependencies(core, rev, "SELECT * FROM items")
            assert probes["n"] == 2
            assert dict(r3[4])["note"] == "VARCHAR"

        # View redefinition and drop invalidate cache
        core.save_view("v1", "SELECT id, 'a' AS x FROM items")
        with cat.read() as rev:
            rv1 = extract_sql_dependencies(core, rev, "SELECT * FROM v1")
            assert dict(rv1[4]) == {"id": "BIGINT", "x": "VARCHAR"}
        core.save_view("v1", "SELECT id, 42 AS x, 'y' AS extra FROM items")
        with cat.read() as rev:
            rv2 = extract_sql_dependencies(core, rev, "SELECT * FROM v1")
            assert dict(rv2[4]) == {"id": "BIGINT", "x": "INTEGER", "extra": "VARCHAR"}
        core.drop("v1")
        with cat.read() as rev:
            with pytest.raises(LaceleafError) as exc_drop:
                extract_sql_dependencies(core, rev, "SELECT * FROM v1")
            assert exc_drop.value.code == "invalid_sql"

        # Project search-chain shadowing invalidates cache on add and drop
        core.ensure_project("p")
        with cat.read() as rev:
            rp1 = extract_sql_dependencies(core, rev, "SELECT * FROM items", project="p")
            assert rp1[2] == ("items",)
            assert "tag" not in dict(rp1[4])
        core.write_keyed("p.items", [{"id": 1, "tag": "local"}], keys=["id"])
        with cat.read() as rev:
            rp2 = extract_sql_dependencies(core, rev, "SELECT * FROM items", project="p")
            assert rp2[2] == ("p.items",)
            assert "tag" in dict(rp2[4])
        core.drop("p.items")
        with cat.read() as rev:
            rp3 = extract_sql_dependencies(core, rev, "SELECT * FROM items", project="p")
            assert rp3[2] == ("items",)

        # _laceleaf_citations presence invalidates cached main.citations dependency
        with cat.read() as rev:
            rc1 = extract_sql_dependencies(core, rev, "SELECT * FROM citations")
            assert rc1[5] is True and "_laceleaf_citations" not in rc1[2]
        uref = core.query_rows("SELECT unit_ref FROM items WHERE id = 2")[0]["unit_ref"]
        c = core.cite(uref, "hello", field="note")
        core.write_keyed("claims", [{"id": 1, "cite": c}], keys=["id"], cite_columns=["cite"])
        with cat.read() as rev:
            assert "_laceleaf_citations" in rev.relations
            rc2 = extract_sql_dependencies(core, rev, "SELECT * FROM citations")
            assert rc2[5] is True and "_laceleaf_citations" in rc2[2]

        # Uncommitted tx (same revision int) invalidates immediately on set_relation and drop_relation
        with pytest.raises(RuntimeError, match="abort_tx"):
            with cat.write() as tx:
                rev_before = tx.revision
                before_tx = extract_sql_dependencies(core, tx, "SELECT * FROM items")
                assert "extra_col" not in dict(before_tx[4])
                desc = tx.relations["items"]
                tx.set_relation(replace(desc, schema=(*desc.schema, ("extra_col", "BIGINT"))))
                assert tx.revision == rev_before
                after_tx = extract_sql_dependencies(core, tx, "SELECT * FROM items")
                assert dict(after_tx[4])["extra_col"] == "BIGINT"
                tx.drop_relation("items")
                with pytest.raises(LaceleafError) as exc_tx_drop:
                    extract_sql_dependencies(core, tx, "SELECT * FROM items")
                assert exc_tx_drop.value.code == "invalid_sql"
                raise RuntimeError("abort_tx")

        # External table functions are never cached in _dep_cache
        with cat.read() as rev:
            cache_before = len(core._dep_cache)
            extract_sql_dependencies(core, rev, "SELECT * FROM range(3)")
            assert ("SELECT * FROM range(3)", None) not in core._dep_cache
            assert len(core._dep_cache) == cache_before
    finally:
        core.close()
    assert core._dep_box[0] is None
    assert len(core._dep_cache) == 0


def test_warm_read_cursor_concurrency_state_change_and_bucket_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_read_cursor shares warm cursors on identical state, falls back cleanly under concurrent state change, and closes on Bucket.close()."""
    from concurrent.futures import ThreadPoolExecutor

    import laceleaf

    root = tmp_path / "warm_read_cursor"
    with laceleaf.open(root, create=True) as b:
        from laceleaf.core import pool as core_pool

        b.add_table("items", [{"id": 1, "v": 10}, {"id": 2, "v": 20}], key="id")
        b._release_cached_handles(drop_warm_conn=True)
        core_pool._drain_idle_binds(b.core._idle_binds, b.core._read_lock, b.core._idle_epoch)

        binds = {"n": 0}
        orig_bind = core_bind.bind_connection

        def _counting_bind(*args: Any, **kwargs: Any) -> Any:
            binds["n"] += 1
            return orig_bind(*args, **kwargs)

        monkeypatch.setattr(core_bind, "bind_connection", _counting_bind)

        # Repeated query_rows on the exact same revision share one bound connection
        with b.core._read_rev() as rev1:
            assert len(b.core.query_rows("SELECT id FROM items", rev=rev1)) == 2
            assert len(b.core.query_rows("SELECT id, v FROM items ORDER BY id", rev=rev1)) == 2
            assert binds["n"] == 1

            # Hold rev1 active while state mutates and a second reader queries rev2
            with b.core._read_cursor(rev1) as c1:
                reg = b.core.__dict__["_bind_registry"]
                assert len(reg.checked_out) == 1
                warm_ref = next(iter(reg.checked_out.values()))
                b.add_table("items", [{"id": 3, "v": 30}], key="id", mode="append")
                with b.core._read_rev() as rev2, b.core._read_cursor(rev2) as c2:
                    # Held rev1 entry stayed untouched while c1 was active; c2 used its own connection
                    assert reg.checked_out.get(id(warm_ref.con)) is warm_ref
                    assert c2.execute("SELECT count(*) FROM items").fetchone() == (3,)
                assert c1.execute("SELECT count(*) FROM items").fetchone() == (2,)

        # After c1 exits, next read sees the updated revision cleanly
        assert len(b.core.query_rows("SELECT id FROM items")) == 3

        # Concurrent shared-handle query_rows across threads
        def _q(_: int) -> int:
            return len(b.core.query_rows("SELECT id FROM items"))

        with ThreadPoolExecutor(max_workers=6) as pool:
            assert list(pool.map(_q, range(18))) == [3] * 18

        core = b.core
        assert core._idle_binds or core.__dict__["_bind_registry"].shared_warm is not None
    # Bucket.close() closed both Core dep and pooled read connections
    assert core._dep_box[0] is None
    assert core._idle_binds == []
    assert len(core.__dict__["_bind_registry"].checked_out) == 0
    assert core.__dict__["_bind_registry"].shared_warm is None


def test_diamond_recipe_dag_end_to_end_and_perf(tmp_path: Path) -> None:
    """Depth=3 diamond recipe DAG (10 stages, 4 rows with Citation forwarding) completes with exact results and fast define."""
    import time

    import laceleaf
    from laceleaf.units import Citation

    root = tmp_path / "diamond_dag"
    with laceleaf.open(root, create=True) as b:
        b.add_table("docs", [{"id": i, "text": f"doc {i}"} for i in range(4)], key="id")

        @laceleaf.tool(columns={"v": int, "c": Citation}, name="s0")
        def s0(row):
            return {"v": row["id"] + 1, "c": row.cite()}

        def make_stage(name: str):
            @laceleaf.tool(columns={"v": int, "c": Citation}, name=name)
            def fn(row):
                tot = sum(r["v"] for rs in row.using.values() for r in rs)
                first_cite = next(iter(row.using.values()))[0]["c"]
                return {"v": tot + 1, "c": first_cite}

            return fn

        t0 = time.perf_counter()
        b.define("s0", s0, over="docs")
        for stage in ("a1", "b1", "c1"):
            b.define(stage, make_stage(stage), over="docs", using="s0")
        b.define("a2", make_stage("a2"), over="docs", using=("a1", "b1"))
        b.define("b2", make_stage("b2"), over="docs", using=("b1", "c1"))
        b.define("c2", make_stage("c2"), over="docs", using=("a1", "c1"))
        b.define("d1", make_stage("d1"), over="docs", using=("a2", "b2"))
        b.define("d2", make_stage("d2"), over="docs", using=("b2", "c2"))
        b.define("final", make_stage("final"), over="docs", using=("d1", "d2"))
        define_elapsed = time.perf_counter() - t0
        assert define_elapsed < 5.0

        b.refresh()
        rows = sorted(b["final"].rows(), key=lambda r: r["id"])
        # s0 = id+1; a1=b1=c1 = id+2; a2=b2=c2 = 2*id+5; d1=d2 = 4*id+11; final = 8*id+23
        assert [r["v"] for r in rows] == [8 * i + 23 for i in range(4)]
        assert all(isinstance(r["c"], Citation) and r["c"].ref for r in rows)
        core = b.core
    assert core._dep_box[0] is None
    assert core._idle_binds == []
    assert len(core.__dict__["_bind_registry"].checked_out) == 0


def test_save_view_rejects_invalid_leaf_view_semantics_without_committing(tmp_path: Path) -> None:
    """Leaf view referencing table-only pseudo-column `rowid` raises invalid_sql without committing."""
    import laceleaf

    with laceleaf.open(tmp_path / "leaf_view_rowid", create=True) as b:
        b.add_table("items", [{"id": 1}], key="id")
        rev_after_items = b.catalog.head_revision()

        # New leaf view using table-only `rowid` must fail before committing and leave catalog & reads intact.
        with pytest.raises(laceleaf.LaceleafError) as exc_new:
            b.save_view("bad_new", "SELECT rowid FROM items")
        assert exc_new.value.code == "invalid_sql"
        assert b.catalog.head_revision() == rev_after_items
        assert b.sql("SELECT id FROM items").fetchall() == [(1,)]

        # Valid leaf view commits cleanly; redefining it to `SELECT rowid FROM items` must also fail before committing.
        b.save_view("v", "SELECT id FROM items")
        rev_after_v = b.catalog.head_revision()
        assert b.sql("SELECT id FROM v").fetchall() == [(1,)]

        with pytest.raises(laceleaf.LaceleafError) as exc_redef:
            b.save_view("v", "SELECT rowid FROM items")
        assert exc_redef.value.code == "invalid_sql"
        assert b.catalog.head_revision() == rev_after_v
        assert b.sql("SELECT id FROM v").fetchall() == [(1,)]
        assert b.sql("SELECT id FROM items").fetchall() == [(1,)]






def test_closed_core_reads_key_state_without_reopening_cached_database(core_env) -> None:
    catalog, core, _ = core_env
    core.write_keyed("items", [{"id": 1}], keys=["id"])
    with catalog.read() as revision:
        desc = revision.relations["items"]
    expected = core._current_key_state(desc)
    core.close()
    assert core._current_key_state(desc) == expected
    assert core._dep_box[0] is None
