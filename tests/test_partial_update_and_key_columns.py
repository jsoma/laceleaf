"""Tests for Friction #2: Relation.key_columns, optional key=, untouched unit_ref round-trip, and partial=True."""
from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import pytest

import laceleaf
from laceleaf import Citation, LaceleafError


def test_relation_key_columns_across_relation_kinds(b: laceleaf.Bucket, tmp_path: Path) -> None:
    b.add_table("single", [{"id": 1, "name": "a"}], key="id")
    b.add_table("comp", [{"dept": "eng", "code": 10, "val": "x"}], key=["dept", "code"])
    b.save_view("v_single", "SELECT * FROM single")

    @laceleaf.tool(columns={"upper": str})
    def to_upper(row: laceleaf.Row) -> dict[str, str]:
        return {"upper": str(row["name"]).upper()}

    layer = b["single"].run(to_upper, into="upper_layer", strict=True)

    assert b["single"].key_columns == ("id",)
    assert b["comp"].key_columns == ("dept", "code")
    assert b["v_single"].key_columns == ()
    assert layer.key_columns == ()
    assert b["upper_layer"].key_columns == ()
    assert b["single"].filter("id = 1").key_columns == ()
    assert b.sql("SELECT * FROM single").key_columns == ()


def test_add_table_optional_key_on_existing_and_new(b: laceleaf.Bucket) -> None:
    assert b.add_table("keyless", [{"id": 1, "v": "a"}]).key_columns == ()

    b.add_table("items", [{"id": 1, "v": "a"}], key="id")
    # Append and replace without repeating key=
    s_app = b.add_table("items", [{"id": 1, "v": "b"}, {"id": 2, "v": "c"}]).summary
    assert (s_app.added, s_app.changed) == (1, 1)
    assert b.sql("SELECT id, v FROM items ORDER BY id").fetchall() == [(1, "b"), (2, "c")]

    s_rep = b.add_table("items", [{"id": 2, "v": "c2"}], mode="replace").summary
    assert (s_rep.changed, s_rep.removed) == (1, 1)
    assert b.sql("SELECT id, v FROM items ORDER BY id").fetchall() == [(2, "c2")]

    # Composite key omitted on update
    b.add_table("comp", [{"a": 1, "b": "x", "v": 10}], key=["a", "b"])
    b.add_table("comp", [{"a": 1, "b": "x", "v": 20}, {"a": 2, "b": "y", "v": 30}])
    assert b.sql("SELECT a, b, v FROM comp ORDER BY a, b").fetchall() == [(1, "x", 20), (2, "y", 30)]

    # Mismatched explicit key= still fails
    with pytest.raises(LaceleafError) as exc_diff:
        b.add_table("items", [{"id": 2, "v": "d"}], key="v")
    assert exc_diff.value.code == "key_differs"

    # Non-keyed existing relation fails with policy_violation
    b.save_view("items_view", "SELECT * FROM items")
    with pytest.raises(LaceleafError) as exc_pol:
        b.add_table("items_view", [{"id": 2, "v": "d"}])
    assert exc_pol.value.code == "policy_violation"


def test_untouched_unit_ref_round_trip_and_bogus_rejection(b: laceleaf.Bucket) -> None:
    # New table with unit_ref still triggers reserved-column error
    with pytest.raises(LaceleafError) as exc_new:
        b.add_table("brand_new", [{"unit_ref": "x", "id": 1}], key="id")
    assert exc_new.value.code == "invalid_argument"
    assert "reserved" in exc_new.value.message

    b.add_table("t", [{"id": 1, "v": "a"}, {"id": 2, "v": "b"}], key="id")
    rows = b["t"].order("id").rows()
    ref1_before, ref2_before = rows[0]["unit_ref"], rows[1]["unit_ref"]

    # Round-trip untouched rows -> no-op (zero changes, unit_refs unchanged)
    s_noop = b.add_table("t", rows).summary
    assert (s_noop.added, s_noop.changed, s_noop.unchanged) == (0, 0, 2)
    assert [r["unit_ref"] for r in b["t"].order("id").rows()] == [ref1_before, ref2_before]

    # Edit row 1, leave row 2 untouched, add row 3 with unit_ref=None
    edited = [dict(rows[0], v="a2"), dict(rows[1]), {"unit_ref": None, "id": 3, "v": "c"}]
    s_edit = b.add_table("t", edited).summary
    assert (s_edit.added, s_edit.changed, s_edit.unchanged) == (1, 1, 1)
    after = b["t"].order("id").rows()
    assert after[0]["v"] == "a2" and after[0]["unit_ref"] != ref1_before
    assert after[1]["v"] == "b" and after[1]["unit_ref"] == ref2_before
    assert after[2]["v"] == "c"

    # Relation / Arrow round-trip with untouched unit_ref column also works
    arrow_rt = b["t"].to_arrow_table()
    s_arrow = b.add_table("t", arrow_rt, mode="replace").summary
    assert (s_arrow.added, s_arrow.changed, s_arrow.unchanged, s_arrow.removed) == (0, 0, 3, 0)

    # Explicit types={"unit_ref": str} is still refused
    with pytest.raises(LaceleafError) as exc_type:
        b.add_table("t", after, types={"unit_ref": str})
    assert exc_type.value.code == "invalid_argument"

    # Mismatched unit_ref on existing key is rejected atomically
    with pytest.raises(LaceleafError) as exc_mismatch:
        b.add_table("t", [{"unit_ref": "t:1.999", "id": 1, "v": "bad"}])
    assert exc_mismatch.value.code == "invalid_argument"
    assert "unit_ref" in exc_mismatch.value.message

    # Another row's unit_ref swapped onto key 1 is rejected
    with pytest.raises(LaceleafError) as exc_swap:
        b.add_table("t", [{"unit_ref": ref2_before, "id": 1, "v": "swap"}])
    assert exc_swap.value.code == "invalid_argument"

    # Non-None unit_ref on a brand new key is rejected
    with pytest.raises(LaceleafError) as exc_new_key:
        b.add_table("t", [{"unit_ref": "t:99.0", "id": 99, "v": "forged"}])
    assert exc_new_key.value.code == "invalid_argument"

    # Verify table state remained intact after all rejected writes
    assert b.sql("SELECT id, v FROM t ORDER BY id").fetchall() == [(1, "a2"), (2, "b"), (3, "c")]


def test_partial_update_validation_and_strict_schema(b: laceleaf.Bucket) -> None:
    # Rejects non-existent table
    with pytest.raises(LaceleafError) as exc_missing:
        b.add_table("nope", [{"id": 1, "v": "a"}], key="id", partial=True)
    assert exc_missing.value.code == "invalid_argument"

    b.add_table("t", [{"id": 1, "status": "draft", "note": "keep"}], key="id")

    # Rejects mode="replace" with partial=True
    with pytest.raises(LaceleafError) as exc_rep:
        b.add_table("t", [{"id": 1, "status": "ok"}], mode="replace", partial=True)
    assert exc_rep.value.code == "invalid_argument"

    # Rejects non-bool partial
    with pytest.raises(LaceleafError) as exc_bool:
        b.add_table("t", [{"id": 1, "status": "ok"}], partial="yes")  # type: ignore[arg-type]
    assert exc_bool.value.code == "invalid_argument"

    # Still rejects unexpected extra columns with columns_differ
    with pytest.raises(LaceleafError) as exc_extra:
        b.add_table("t", [{"id": 1, "status": "ok", "unexpected": 123}], partial=True)
    assert exc_extra.value.code == "columns_differ"

    # Still rejects missing key column
    with pytest.raises(LaceleafError) as exc_no_key:
        b.add_table("t", [{"status": "ok"}], partial=True)
    assert exc_no_key.value.code == "columns_differ"

    # Table untouched after errors
    assert b.sql("SELECT id, status, note FROM t").fetchall() == [(1, "draft", "keep")]


def _seed_awards_table(b: laceleaf.Bucket, src: Path) -> tuple[str, str]:
    b.add_files("files", [src])
    f_ref = b["files"].rows()[0]["unit_ref"]
    c_vendor = b.cite(f_ref, "Northstar Water")
    c_amount = b.cite(f_ref, "$12,500")
    b.add_table(
        "awards",
        [
            {
                "dept": "water", "id": 1, "status": "draft", "note": "initial review",
                "amount": Decimal("12500.00"), "tags": ["priority"],
                "cite": c_vendor, "extra_cites": [c_vendor, c_amount],
            },
            {
                "dept": "water", "id": 2, "status": "draft", "note": "untouched row",
                "amount": Decimal("500.00"), "tags": ["routine"],
                "cite": c_amount, "extra_cites": [c_amount],
            },
        ],
        key=["dept", "id"],
        types={"amount": Decimal, "tags": list[str], "cite": Citation, "extra_cites": list[Citation]},
    )
    return c_vendor.ref, c_amount.ref


def test_partial_update_preserves_omitted_columns_and_typed_citations_across_reopen(tmp_path: Path) -> None:
    src = tmp_path / "memo.txt"
    src.write_text("Contract CB-101 awarded to Northstar Water for $12,500.", encoding="utf-8")
    bpath = tmp_path / "partial_cites.bucket"

    with laceleaf.open(bpath, create=True) as b:
        vendor_ref, amount_ref = _seed_awards_table(b, src)
        r1_before = b["awards"].filter("id = 1").rows()[0]

        # Partial no-op update leaves unit_ref unchanged
        s_noop = b.add_table("awards", [{"dept": "water", "id": 1, "status": "draft"}], partial=True).summary
        assert (s_noop.added, s_noop.changed, s_noop.unchanged) == (0, 0, 1)
        assert b["awards"].filter("id = 1").rows()[0]["unit_ref"] == r1_before["unit_ref"]

        # Partial update on row 1 (with untouched unit_ref) + new key row 3 (omitting most columns)
        s_upd = b.add_table(
            "awards",
            [
                {"unit_ref": r1_before["unit_ref"], "dept": "water", "id": 1, "status": "approved"},
                {"dept": "water", "id": 3, "status": "pending"},
            ],
            partial=True,
        ).summary
        assert (s_upd.added, s_upd.changed, s_upd.unchanged) == (1, 1, 0)

        # Second partial update (multi-part dedup_keyed_sql path): update note on row 1, clear note on row 2
        s_upd2 = b.add_table(
            "awards",
            [{"dept": "water", "id": 1, "note": "finalized"}, {"dept": "water", "id": 2, "note": None}],
            partial=True,
        ).summary
        assert (s_upd2.added, s_upd2.changed) == (0, 2)

    # Reopen bucket from disk and verify all preserved columns and typed Citations survive intact
    with laceleaf.open(bpath) as b2:
        r1, r2, r3 = b2["awards"].order("id").rows()
        assert (r1["status"], r1["note"], r1["amount"], r1["tags"]) == (
            "approved", "finalized", Decimal("12500.0000000000"), ["priority"],
        )
        assert isinstance(r1["cite"], Citation) and r1["cite"].quote == "Northstar Water"
        assert [c.quote for c in r1["extra_cites"]] == ["Northstar Water", "$12,500"]

        assert (r2["status"], r2["note"], r2["amount"]) == ("draft", None, Decimal("500.0000000000"))
        assert isinstance(r2["cite"], Citation) and r2["cite"].quote == "$12,500"

        assert (r3["status"], r3["note"], r3["amount"], r3["tags"], r3["cite"], r3["extra_cites"]) == (
            "pending", None, None, None, None, None,
        )
        assert b2.read(vendor_ref).quote == "Northstar Water"
        assert b2.read(amount_ref).quote == "$12,500"
        assert {r["cite"] for r in b2.sql("SELECT cite FROM citations").rows(resolve_citations=False)} == {
            vendor_ref, amount_ref,
        }

        # Partial update after reopen that writes a new Citation preserves untouched columns too
        c_cb = b2.cite(b2["files"].rows()[0]["unit_ref"], "CB-101")
        b2.add_table("awards", [{"dept": "water", "id": 3, "cite": c_cb}], partial=True)
        r3_after = b2["awards"].filter("id = 3").rows()[0]
        assert r3_after["status"] == "pending"
        assert isinstance(r3_after["cite"], Citation) and r3_after["cite"].quote == "CB-101"
