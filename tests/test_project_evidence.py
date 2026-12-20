"""Focused tests for non-`main` project schema `_evidence` views, recipes sync_views, and `status_sql` helpers."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import pytest

import laceleaf
from laceleaf.core.engine import pin_inputs
from laceleaf.errors import LaceleafError
from laceleaf.pipeline import recipes
from laceleaf.storage import status_sql
from laceleaf.units import Citation


def test_project_schema_evidence_forwarding_over_and_keyed_reference(tmp_path: Path) -> None:
    """Forwarding citations from a non-`main` project table works for both `over=` and keyed `reference=` runs."""
    doc = tmp_path / "contract.txt"
    doc.write_text("Bridge contract alpha", encoding="utf-8")

    with laceleaf.open(tmp_path / "proj_fwd", create=True) as b:
        b.add_files("docs", [doc])
        file_ref = b["docs"].rows()[0]["unit_ref"]
        c = b.cite(file_ref, "Bridge contract", label="clause")

        b.project("desk")
        b.add_table(
            "desk.claims",
            [{"id": 1, "note": "alpha", "cite": c}],
            key="id",
            types={"cite": Citation},
        )

        @laceleaf.tool(columns={"out": str})
        def forward_over(row: laceleaf.Row) -> dict[str, Any]:
            return {"out": row["note"], "cite": row["cite"]}

        b.run(forward_over, over="desk.claims", into="forwarded_over", strict=True)
        assert b.sql("SELECT out, cite FROM forwarded_over").fetchall() == [("alpha", [c.ref])]
        assert b.sql("SELECT label, cite FROM forwarded_over_evidence").fetchall() == [("clause", c.ref)]

        b.add_table("items", [{"id": 1}], key="id")

        @laceleaf.tool(columns={"out": str})
        def forward_ref(row: laceleaf.Row) -> dict[str, Any]:
            ref_row = row.reference_rows("desk.claims")[0]
            return {"out": ref_row["note"], "cite": ref_row["cite"]}

        b.run(
            forward_ref,
            over="items",
            reference={"desk.claims": ("id", "id")},
            into="forwarded_ref",
            strict=True,
        )
        assert b.sql("SELECT out, cite FROM forwarded_ref").fetchall() == [("alpha", [c.ref])]
        assert b.sql("SELECT label, cite FROM forwarded_ref_evidence").fetchall() == [("clause", c.ref)]


def test_project_schema_evidence_access_sql_fts_and_collision(tmp_path: Path) -> None:
    """Project-schema `_evidence` views work via indexing, `.evidence`, SQL, saved views, FTS, and collision guards."""
    doc = tmp_path / "contract.txt"
    doc.write_text("Bridge contract alpha", encoding="utf-8")

    with laceleaf.open(tmp_path / "proj_ev", create=True) as b:
        b.add_files("docs", [doc])
        file_ref = b["docs"].rows()[0]["unit_ref"]
        c = b.cite(file_ref, "Bridge contract", label="clause")

        desk = b.project("desk")
        b.add_table(
            "desk.claims",
            [{"id": 1, "note": "alpha", "cite": c}],
            key="id",
            types={"cite": Citation},
        )
        claim_ref = b.sql('SELECT unit_ref FROM "desk"."claims"').fetchone()[0]
        expected = [(claim_ref, "clause", c.ref)]

        assert desk["claims_evidence"].fetchall() == expected
        assert b["desk.claims_evidence"].fetchall() == expected
        assert b["desk.claims"].evidence.fetchall() == expected
        assert desk.sql("SELECT result_ref, label, cite FROM claims_evidence").fetchall() == expected
        assert b.sql('SELECT result_ref, label, cite FROM "desk"."claims_evidence"').fetchall() == expected

        b.save_view("desk.claim_ev_view", "SELECT result_ref, label, cite FROM claims_evidence")
        assert desk.sql("SELECT * FROM claim_ev_view").fetchall() == expected

        hits = b["desk.claims_evidence"].search("clause", column="label").fetchall()
        assert len(hits) == 1
        assert hits[0][0] == claim_ref

        with pytest.raises(LaceleafError) as exc:
            b.add_table("desk.claims_evidence", [{"id": 1}], key="id")
        assert exc.value.code == "name_collision"


def test_recipes_sync_views_uses_duckdb_evidence_ref_for_project_schema_made_layer(tmp_path: Path) -> None:
    """`recipes.sync_views` resolves project-schema `made` layers via `duckdb_evidence_ref` without `main.` bypass."""
    doc = tmp_path / "memo.txt"
    doc.write_text("Bridge contract alpha", encoding="utf-8")

    @laceleaf.tool(columns={"note": str})
    def extract(f: laceleaf.File) -> dict[str, Any]:
        return {"note": "alpha", "cite": f.cite("Bridge contract", label="clause")}

    with laceleaf.open(tmp_path / "recipe_ev", create=True) as b:
        b.add_files("docs", [doc])
        file_ref = b["docs"].rows()[0]["unit_ref"]
        desk = b.project("desk")
        desk.define("extract", extract, over="docs")
        desk.refresh()

        ev_rows = desk["extract_evidence"].fetchall()
        assert len(ev_rows) == 1
        assert ev_rows[0][1] == "clause"
        assert desk.sql("SELECT label, cite FROM extract_evidence").fetchall() == [(ev_rows[0][1], ev_rows[0][2])]

        # Directly exercise `recipes.sync_views` when a stage's published `made` layer lives in a non-`main` schema.
        c = b.cite(file_ref, "Bridge contract", label="proj_clause")
        with b.core._read_rev() as rev:
            pin = pin_inputs(rev, sources=["_files__docs"])
        b.core.publish_derived(
            "desk.made_layer",
            [{"input_unit_ref": file_ref, "note": "alpha", "cite": c}],
            pin=pin,
            cite_columns=["cite"],
            meta_extra={"sources": ["_files__docs"]},
        )
        made_ref = b.sql('SELECT unit_ref FROM "desk"."made_layer"').fetchone()[0]

        desk.define("stage", extract, over="docs")
        with recipes.writing(b) as (ctx, tx):
            ctx.published.setdefault("desk", {})["stage"] = "desk.made_layer"
            recipes.sync_views(ctx, tx)

        assert b.sql('SELECT result_ref, label, cite FROM "desk"."stage_evidence"').fetchall() == [
            (made_ref, "proj_clause", c.ref)
        ]


def test_status_sql_shared_fingerprint_and_refk_codec() -> None:
    """`status_sql` encodes/decodes mixed-type `_laceleaf_refk_` keys and matches whole/keyed fingerprint SQL."""
    assert status_sql.encode_refk("VARCHAR", None) is None
    assert status_sql.encode_refk("VARCHAR", "abc") == '["VARCHAR","abc"]'
    assert status_sql.encode_refk("BIGINT", 42) == '["BIGINT","42"]'
    assert status_sql.strip_key_col(status_sql.key_col("dept")) == "dept"
    assert status_sql.strip_key_col("dept") is None
    assert status_sql.strip_refk_col(status_sql.refk_col("dept")) == "dept"
    assert status_sql.strip_refk_col("dept") is None

    con = duckdb.connect(":memory:")
    try:
        con.execute("CREATE TABLE refs (k VARCHAR, v VARCHAR)")
        con.execute("INSERT INTO refs VALUES ('a', '1'), ('a', '2'), ('b', '3'), (NULL, 'ignored')")

        # Whole-relation fingerprint is order-independent and matches `whole_ref_fingerprint_sql`.
        fp1 = status_sql.whole_ref_fingerprint(con, "refs")
        con.execute("CREATE TABLE refs_rev AS SELECT * FROM refs ORDER BY k DESC NULLS FIRST, v DESC")
        fp2 = status_sql.whole_ref_fingerprint(con, "refs_rev")
        assert fp1 == fp2 and fp1 != "empty"

        # Keyed fingerprints + refk_lookup_sql across VARCHAR, NULL, and missing keys.
        fps_sql = status_sql.keyed_ref_fingerprints_sql("refs", "k")
        fps = dict(con.execute(fps_sql).fetchall())
        assert set(fps) == {"a", "b"}

        con.execute("CREATE TABLE backing_str (input_unit_ref VARCHAR, _laceleaf_refk_k VARCHAR)")
        con.execute(
            "INSERT INTO backing_str VALUES (?, ?), (?, ?), (?, ?)",
            [
                "u:1.0", status_sql.encode_refk("VARCHAR", "a"),
                "u:2.0", status_sql.encode_refk("VARCHAR", "missing"),
                "u:3.0", status_sql.encode_refk("VARCHAR", None),
            ],
        )
        lookup_str = status_sql.refk_lookup_sql(con, "backing_str", status_sql.refk_col("k"), fps_sql)
        got_str = dict(con.execute(lookup_str).fetchall())
        assert got_str == {"u:1.0": fps["a"], "u:2.0": "EMPTY", "u:3.0": "NULL"}

        # BIGINT + mixed-type refk lookup against integer reference keys.
        con.execute("CREATE TABLE refs_int (k BIGINT, v VARCHAR)")
        con.execute("INSERT INTO refs_int VALUES (10, 'x'), (20, 'y')")
        fps_int_sql = status_sql.keyed_ref_fingerprints_sql("refs_int", "k")
        fps_int = dict(con.execute(fps_int_sql).fetchall())

        con.execute("CREATE TABLE backing_mix (input_unit_ref VARCHAR, _laceleaf_refk_k VARCHAR)")
        con.execute(
            "INSERT INTO backing_mix VALUES (?, ?), (?, ?), (?, ?)",
            [
                "m:1.0", status_sql.encode_refk("BIGINT", 10),
                "m:2.0", status_sql.encode_refk("INTEGER", 20),
                "m:3.0", None,
            ],
        )
        lookup_int = status_sql.refk_lookup_sql(con, "backing_mix", status_sql.refk_col("k"), fps_int_sql)
        got_int = dict(con.execute(lookup_int).fetchall())
        assert got_int == {"m:1.0": fps_int[10], "m:2.0": fps_int[20], "m:3.0": "NULL"}
    finally:
        con.close()
