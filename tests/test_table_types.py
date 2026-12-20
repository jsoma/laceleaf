"""Tests for explicit opt-in column types on Bucket.add_table(..., types=...)."""
from __future__ import annotations

import datetime
from decimal import Decimal
from pathlib import Path

import pyarrow as pa
import pytest

import laceleaf
from laceleaf.errors import LaceleafError


def test_csv_declared_types_and_default_varchar(tmp_path: Path) -> None:
    csv_path = tmp_path / "payments.csv"
    csv_path.write_text(
        "payment_id,zip_code,amount_usd,count,paid_at,approved\n"
        "P-1,02138,186400.50,3,2026-01-09,true\n"
        "P-2,00501,74250.25,1,2026-01-16,false\n"
        "P-3,10001,,2,2026-01-20,true\n",
        encoding="utf-8",
    )
    b = laceleaf.open(tmp_path / "b", create=True)
    summary = b.add_table(
        "payments",
        csv_path,
        key="payment_id",
        types={
            "amount_usd": Decimal,
            "count": int,
            "paid_at": datetime.date,
            "approved": bool,
        },
    ).summary
    assert summary.added == 3

    # Undeclared zip_code keeps leading zeros as VARCHAR.
    zips = [r[0] for r in b.sql("SELECT zip_code FROM payments ORDER BY payment_id").fetchall()]
    assert zips == ["02138", "00501", "10001"]

    # Declared columns work directly in SQL arithmetic without CAST.
    total_amt, total_count, max_date, n_approved = b.sql(
        "SELECT sum(amount_usd), sum(count), max(paid_at), count(*) FILTER (WHERE approved) FROM payments"
    ).fetchone() or (None, None, None, None)
    assert total_amt == Decimal("260650.7500000000")
    assert total_count == 6
    assert max_date == datetime.date(2026, 1, 20)
    assert n_approved == 2

    # Appending another CSV with the same types= upserts cleanly.
    csv2 = tmp_path / "payments2.csv"
    csv2.write_text(
        "payment_id,zip_code,amount_usd,count,paid_at,approved\n"
        "P-4,02139,100.00,1,2026-02-01,false\n",
        encoding="utf-8",
    )
    s2 = b.add_table(
        "payments",
        csv2,
        key="payment_id",
        types={
            "amount_usd": Decimal,
            "count": int,
            "paid_at": datetime.date,
            "approved": bool,
        },
    ).summary
    assert s2.added == 1
    assert b.sql("SELECT sum(amount_usd) FROM payments").fetchone() == (Decimal("260750.7500000000"),)
    b.close()


def test_csv_declared_types_refuses_unparseable_values_atomically(tmp_path: Path) -> None:
    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("id,amount\n1,100.5\n2,not_a_number\n", encoding="utf-8")
    b = laceleaf.open(tmp_path / "b", create=True)
    with pytest.raises(LaceleafError) as exc_info:
        b.add_table("payments", bad_csv, key="id", types={"amount": float})
    assert exc_info.value.code == "type_mismatch"
    assert "payments" not in b.names()

    # Refuses lossy float -> int truncation on dict input too.
    with pytest.raises(LaceleafError) as exc_lossy:
        b.add_table("nums", [{"id": "1", "n": 12.5}], key="id", types={"n": int})
    assert exc_lossy.value.code == "type_mismatch"
    assert "nums" not in b.names()

    # Refuses unknown column names and unsupported types.
    good_csv = tmp_path / "good.csv"
    good_csv.write_text("id,amount\n1,10\n", encoding="utf-8")
    with pytest.raises(LaceleafError) as exc_unknown:
        b.add_table("ok", good_csv, key="id", types={"missing": float})
    assert exc_unknown.value.code == "invalid_argument"
    with pytest.raises(LaceleafError) as exc_bad_type:
        b.add_table("ok", good_csv, key="id", types={"amount": list})
    assert exc_bad_type.value.code == "invalid_argument"

    # All-NULL declared column still preserves its declared type (not NO_TYPE).
    null_csv = tmp_path / "nulls.csv"
    null_csv.write_text("id,amount\n1,\n", encoding="utf-8")
    b.add_table("nulls", null_csv, key="id", types={"amount": float})
    assert b.sql("SELECT sum(amount) FROM nulls").fetchone() == (None,)
    # Appending unparseable text or lossless VARCHAR without types= fails with type_mismatch because column is DOUBLE.
    with pytest.raises(LaceleafError) as exc_mm:
        b.add_table("nulls", good_csv, key="id", infer_types=False)
    assert exc_mm.value.code == "type_mismatch"
    with pytest.raises(LaceleafError) as exc_mm2:
        b.add_table("nulls", bad_csv, key="id")
    assert exc_mm2.value.code == "type_mismatch"
    b.close()


def test_csv_declared_types_refuses_lossy_int_and_decimal_preserving_existing_table(tmp_path: Path) -> None:
    """CSV text values that would silently round for int ('1.5') or Decimal ('1.00000000001') are refused atomically."""
    b = laceleaf.open(tmp_path / "b", create=True)

    # Seed valid initial table.
    seed_csv = tmp_path / "seed.csv"
    seed_csv.write_text("id,qty,amt\n007,10,104.25\n", encoding="utf-8")
    assert b.add_table("ledger", seed_csv, key="id", types={"qty": int, "amt": Decimal}).summary.added == 1

    # Mixed valid + lossy int ('1.5') in the same batch must fail and leave existing table untouched.
    lossy_int_csv = tmp_path / "lossy_int.csv"
    lossy_int_csv.write_text("id,qty,amt\n008,5,20.00\n009,1.5,30.00\n", encoding="utf-8")
    with pytest.raises(LaceleafError) as exc_int:
        b.add_table("ledger", lossy_int_csv, key="id", types={"qty": int, "amt": Decimal})
    assert exc_int.value.code == "type_mismatch"
    assert b.sql("SELECT id, qty, amt FROM ledger").fetchall() == [("007", 10, Decimal("104.2500000000"))]

    # Mixed valid + lossy fixed-decimal ('1.00000000001', 11 fractional digits) must fail and leave table untouched.
    lossy_dec_csv = tmp_path / "lossy_dec.csv"
    lossy_dec_csv.write_text("id,qty,amt\n008,5,20.00\n009,2,1.00000000001\n", encoding="utf-8")
    with pytest.raises(LaceleafError) as exc_dec:
        b.add_table("ledger", lossy_dec_csv, key="id", types={"qty": int, "amt": Decimal})
    assert exc_dec.value.code == "type_mismatch"
    assert b.sql("SELECT id, qty, amt FROM ledger").fetchall() == [("007", 10, Decimal("104.2500000000"))]

    # Exact trailing zeros past 10 digits ('1.50000000000') remain exact and succeed.
    exact_dec_csv = tmp_path / "exact_dec.csv"
    exact_dec_csv.write_text("id,qty,amt\n008,5,1.50000000000\n", encoding="utf-8")
    assert b.add_table("ledger", exact_dec_csv, key="id", types={"qty": int, "amt": Decimal}).summary.added == 1
    assert b.sql("SELECT id, qty, amt FROM ledger ORDER BY id").fetchall() == [
        ("007", 10, Decimal("104.2500000000")),
        ("008", 5, Decimal("1.5000000000")),
    ]
    b.close()


def test_empty_dict_sequence_with_existing_table_or_declared_types(tmp_path: Path) -> None:
    """Empty dict sequences work when creating a table with types= or updating an existing table."""
    b = laceleaf.open(tmp_path / "b", create=True)

    # New empty table without types= still fails cleanly.
    with pytest.raises(LaceleafError) as exc_untyped:
        b.add_table("unknown_empty", [], key="id")
    assert exc_untyped.value.code == "invalid_argument"

    # New empty table WITH types= succeeds, preserves schema, and accepts later inserts.
    s_new = b.add_table(
        "edits",
        [],
        key="group_key",
        mode="replace",
        types={"group_key": str, "count": int, "summary_override": str},
    ).summary
    assert (s_new.added, s_new.removed) == (0, 0)
    assert b.sql("SELECT count(*) FROM edits").fetchone() == (0,)

    # Inserting matching rows works; mismatched column type is still rejected.
    s_ins = b.add_table(
        "edits",
        [{"group_key": "g1", "count": 3, "summary_override": "manual"}],
        key="group_key",
        mode="append",
    ).summary
    assert s_ins.added == 1
    with pytest.raises(LaceleafError) as exc_mm:
        b.add_table(
            "edits",
            [{"group_key": "g2", "count": "not_int", "summary_override": "x"}],
            key="group_key",
            mode="append",
        )
    assert exc_mm.value.code == "type_mismatch"

    # Empty append on existing table is a safe no-op.
    s_app = b.add_table("edits", [], key="group_key", mode="append").summary
    assert (s_app.added, s_app.changed, s_app.unchanged, s_app.removed) == (0, 0, 0, 0)
    assert b.sql("SELECT count(*) FROM edits").fetchone() == (1,)

    # Empty replace on existing table clears all rows without needing types= or an empty Arrow table.
    s_rep = b.add_table("edits", [], key="group_key", mode="replace").summary
    assert (s_rep.added, s_rep.removed) == (0, 1)
    assert b.sql("SELECT count(*) FROM edits").fetchone() == (0,)

    # Empty replace with explicit matching types= also succeeds; conflicting types= is refused.
    b.add_table(
        "edits",
        [{"group_key": "g3", "count": 7, "summary_override": None}],
        key="group_key",
        mode="replace",
    )
    with pytest.raises(LaceleafError) as exc_conflict:
        b.add_table("edits", [], key="group_key", mode="replace", types={"count": float})
    assert exc_conflict.value.code == "type_mismatch"
    assert b.sql("SELECT count(*) FROM edits").fetchone() == (1,)

    s_rep2 = b.add_table(
        "edits",
        [],
        key="group_key",
        mode="replace",
        types={"group_key": str, "count": int, "summary_override": str},
    ).summary
    assert s_rep2.removed == 1
    assert b.sql("SELECT count(*) FROM edits").fetchone() == (0,)
    b.close()


def test_time_and_timestamptz_keys_run_through_layer_and_empty_select(tmp_path: Path) -> None:
    """Regression for #3388/#3391: TIME and TIMESTAMPTZ source keys convert via DuckDB without ArrowTypeError."""
    import pyarrow as pa

    csv_path = tmp_path / "schedule.csv"
    csv_path.write_text("slot,label\n09:30:00,morning\n14:15:00,afternoon\n", encoding="utf-8")
    b = laceleaf.open(tmp_path / "b", create=True)
    b.add_table("schedule", csv_path, key="slot")

    @laceleaf.tool(columns={"tag": str})
    def tag_slot(row: laceleaf.Row) -> dict[str, str]:
        return {"tag": f"{row['slot']}:{row['label']}"}

    rel = b["schedule"].run(tag_slot, into="tagged", strict=True)
    assert rel.summary.processed == 2
    rows = b.sql("SELECT slot, tag FROM tagged ORDER BY slot").fetchall()
    assert rows == [
        (datetime.time(9, 30), "09:30:00:morning"),
        (datetime.time(14, 15), "14:15:00:afternoon"),
    ]

    # TIMESTAMPTZ-keyed table (via Arrow timestamp with tz) also runs cleanly through a layer.
    t1 = datetime.datetime(2026, 1, 10, 12, 0, tzinfo=datetime.UTC)
    t2 = datetime.datetime(2026, 1, 11, 15, 30, tzinfo=datetime.UTC)
    tz_tbl = pa.table({
        "occurred_at": pa.array([t1, t2], type=pa.timestamp("us", tz="UTC")),
        "note": ["a", "b"],
    })
    b.add_table("events", tz_tbl, key="occurred_at")

    @laceleaf.tool(columns={"upper": str})
    def up(row: laceleaf.Row) -> dict[str, str]:
        return {"upper": str(row["note"]).upper()}

    rel_tz = b["events"].run(up, into="events_up", strict=True)
    assert rel_tz.summary.processed == 2
    tz_rows = b.sql("SELECT occurred_at, upper FROM events_up ORDER BY occurred_at").fetchall()
    assert len(tz_rows) == 2
    assert [u for _, u in tz_rows] == ["A", "B"]
    assert all(isinstance(ts, datetime.datetime) and ts.tzinfo is not None for ts, _ in tz_rows)

    # Struct with spaced field name parses via DuckDB sqltype; unknown type fails explicitly instead of string fallback.
    from laceleaf.schema import duck_to_arrow

    struct_type = duck_to_arrow('STRUCT("first name" VARCHAR, n INTEGER)')
    assert pa.types.is_struct(struct_type)
    assert duck_to_arrow('"NULL"') == pa.string()
    with pytest.raises(LaceleafError) as exc_bad_duck:
        duck_to_arrow("not_a_duck_type")
    assert exc_bad_duck.value.code == "invalid_argument"
    assert "not_a_duck_type" in str(exc_bad_duck.value)
    b.close()


def test_add_table_replace_adds_dict_columns_and_reruns_derived_layer(tmp_path: Path) -> None:
    """#9827: list-of-dicts replace adds new columns without types=, bumps unit_ref, and reruns downstream layers."""
    b = laceleaf.open(tmp_path / "b", create=True)
    try:
        b.add_table(
            "items",
            [{"id": 1, "name": "alpha"}, {"id": 2, "name": "beta"}],
            key="id",
        )
        refs_before = dict(b.sql("SELECT id, unit_ref FROM items").fetchall())

        calls: list[tuple[int, str | None]] = []

        @laceleaf.tool(columns={"summary": str})
        def summarize(row: laceleaf.Row) -> dict[str, str]:
            score = row.get("score")
            note = row.get("note")
            calls.append((int(row["id"]), note))
            return {"summary": f"{row['name']}:{score}:{note}"}

        r1 = b["items"].run(summarize, into="summaries", strict=True)
        assert r1.summary.processed == 2
        assert len(calls) == 2

        # Replace adding int, str, and all-None nullable columns without types=.
        s = b.add_table(
            "items",
            [
                {"id": 1, "name": "alpha", "score": 10, "tag": "hi", "note": None},
                {"id": 2, "name": "beta", "score": 20, "tag": None, "note": None},
            ],
            key="id",
            mode="replace",
        ).summary
        assert (s.added, s.changed, s.unchanged, s.removed) == (0, 2, 0, 0)

        with b.catalog.read() as rev:
            assert rev.relations["items"].schema == (
                ("id", "BIGINT"),
                ("name", "VARCHAR"),
                ("score", "BIGINT"),
                ("tag", "VARCHAR"),
                ("note", '"NULL"'),
            )
            assert rev.relations["items"].keys == ("id",)

        assert b.sql("SELECT id, name, score, tag, note FROM items ORDER BY id").fetchall() == [
            (1, "alpha", 10, "hi", None),
            (2, "beta", 20, None, None),
        ]

        # Entity prefixes are preserved while versions bump, triggering downstream rerun.
        refs_after = dict(b.sql("SELECT id, unit_ref FROM items").fetchall())
        for k in (1, 2):
            assert refs_after[k] != refs_before[k]
            assert refs_after[k].rpartition(".")[0] == refs_before[k].rpartition(".")[0]

        r2 = b["items"].run(summarize, into="summaries", strict=True)
        assert r2.summary.processed == 2
        assert b.sql("SELECT id, summary FROM summaries ORDER BY id").fetchall() == [
            (1, "alpha:10:None"),
            (2, "beta:20:None"),
        ]

        # Nullable column resolves its type cleanly on a subsequent append.
        b.add_table(
            "items",
            [{"id": 3, "name": "gamma", "score": 30, "tag": "ok", "note": "typed"}],
            key="id",
            mode="append",
        )
        with b.catalog.read() as rev:
            assert dict(rev.relations["items"].schema)["note"] == "VARCHAR"

        # Case-colliding new columns (against existing or against each other) are refused atomically.
        with pytest.raises(LaceleafError) as exc_ex_case:
            b.add_table(
                "items",
                [{"id": 1, "name": "alpha", "score": 10, "tag": "hi", "note": "x", "Name": "dup"}],
                key="id",
                mode="replace",
            )
        assert exc_ex_case.value.code == "columns_differ"

        with pytest.raises(LaceleafError) as exc_new_case:
            b.add_table(
                "items",
                [{"id": 1, "name": "alpha", "score": 10, "tag": "hi", "note": "x", "Extra": 1, "extra": 2}],
                key="id",
                mode="replace",
            )
        assert exc_new_case.value.code == "columns_differ"
        assert b.sql("SELECT count(*) FROM items").fetchone() == (3,)
    finally:
        b.close()


def test_add_table_replace_arrow_and_additive_citation_columns(tmp_path: Path) -> None:
    """#9827: PyArrow replace adds columns; types= supports additive Citation columns and preserves existing ones."""
    import pyarrow as pa

    src_file = tmp_path / "memo.txt"
    src_file.write_text("Alpha budget line\nBeta audit note\n", encoding="utf-8")

    b = laceleaf.open(tmp_path / "b", create=True)
    try:
        b.add_files("files", [src_file])
        f_ref = b["files"].rows()[0]["unit_ref"]
        c1 = b.cite(f_ref, start=0, end=17)
        c2 = b.cite(f_ref, start=18, end=33)

        # Start with a PyArrow table and replace it adding a new Arrow column.
        b.add_table("ledger", pa.table({"id": [1, 2], "amt": [100, 200]}), key="id")
        b.add_table(
            "ledger",
            pa.table({"id": [1, 2], "amt": [100, 250], "label": ["a", "b"]}),
            key="id",
            mode="replace",
        )
        assert b.sql("SELECT id, amt, label FROM ledger ORDER BY id").fetchall() == [
            (1, 100, "a"),
            (2, 250, "b"),
        ]

        # Add first Citation column + explicit typed column via mode="replace".
        b.add_table(
            "ledger",
            [
                {"id": 1, "amt": 100, "label": "a", "ratio": 0.5, "c1": c1},
                {"id": 2, "amt": 250, "label": "b", "ratio": 1.25, "c1": None},
            ],
            key="id",
            mode="replace",
            types={"ratio": float, "c1": laceleaf.Citation},
        )
        with b.catalog.read() as rev:
            assert rev.relations["ledger"].cite_columns == ("c1",)
            assert dict(rev.relations["ledger"].schema)["ratio"] == "DOUBLE"

        # Add a second Citation column c2 without repeating c1 -> keeps ("c1", "c2").
        b.add_table(
            "ledger",
            [
                {"id": 1, "amt": 100, "label": "a", "ratio": 0.5, "c1": c1, "c2": c2},
                {"id": 2, "amt": 250, "label": "b", "ratio": 1.25, "c2": c2},
            ],
            key="id",
            mode="replace",
            types={"c2": laceleaf.Citation},
        )
        with b.catalog.read() as rev:
            assert rev.relations["ledger"].cite_columns == ("c1", "c2")

        ev_rows = b.sql(
            "SELECT l.id, e.cite FROM ledger l JOIN ledger_evidence e "
            "ON l.unit_ref = e.result_ref ORDER BY l.id, e.cite"
        ).fetchall()
        assert ev_rows == sorted([
            (1, c1.ref),
            (1, c2.ref),
            (2, c2.ref),
        ])
        assert {b.read(ref).quote for _, ref in ev_rows} == {"Alpha budget line", "Beta audit note"}

        # Omitting types= on a later replace preserves both existing citation columns.
        b.add_table(
            "ledger",
            [{"id": 1, "amt": 100, "label": "a", "ratio": 0.5, "c1": c1, "c2": c2}],
            key="id",
            mode="replace",
        )
        with b.catalog.read() as rev:
            assert rev.relations["ledger"].cite_columns == ("c1", "c2")

        # Retyping an existing citation column to a non-VARCHAR type fails with type_mismatch.
        with pytest.raises(LaceleafError) as exc_retype:
            b.add_table(
                "ledger",
                [{"id": 1, "amt": 100, "label": "a", "ratio": 0.5, "c1": 123, "c2": c2}],
                key="id",
                mode="replace",
                types={"c1": int},
            )
        assert exc_retype.value.code == "type_mismatch"

        # Adding a new citation column on mode="append" is still rejected.
        with pytest.raises(LaceleafError) as exc_app_cite:
            b.add_table(
                "ledger",
                [{"id": 3, "amt": 300, "label": "c", "ratio": 2.0, "c3": c1}],
                key="id",
                mode="append",
                types={"c3": laceleaf.Citation},
            )
        assert exc_app_cite.value.code == "type_mismatch"
    finally:
        b.close()


def test_add_table_replace_preserves_strict_guards(tmp_path: Path) -> None:
    """#9827: append, files policy, type changes, missing required cols, and empty replace keep strict guards."""
    import pyarrow as pa

    b = laceleaf.open(tmp_path / "b", create=True)
    try:
        b.add_table("t", [{"id": 1, "val": 10}], key="id")

        # mode="append" still rejects new columns.
        with pytest.raises(LaceleafError) as exc_app:
            b.add_table("t", [{"id": 2, "val": 20, "extra": "nope"}], key="id", mode="append")
        assert exc_app.value.code == "columns_differ"

        # mode="replace" still rejects changing an existing column's type (dict, types=, Arrow).
        with pytest.raises(LaceleafError) as exc_tm_dict:
            b.add_table("t", [{"id": 1, "val": "not_int", "extra": "x"}], key="id", mode="replace")
        assert exc_tm_dict.value.code == "type_mismatch"

        with pytest.raises(LaceleafError) as exc_tm_decl:
            b.add_table("t", [{"id": 1, "val": 10, "extra": "x"}], key="id", mode="replace", types={"val": str})
        assert exc_tm_decl.value.code == "type_mismatch"

        with pytest.raises(LaceleafError) as exc_tm_arrow:
            b.add_table("t", pa.table({"id": [1], "val": ["oops"], "extra": ["x"]}), key="id", mode="replace")
        assert exc_tm_arrow.value.code == "type_mismatch"

        # mode="replace" still rejects missing required existing columns.
        with pytest.raises(LaceleafError) as exc_missing:
            b.add_table("t", [{"id": 1, "extra": "x"}], key="id", mode="replace")
        assert exc_missing.value.code == "columns_differ"

        # mode="replace" with rows=[] preserves existing.schema.
        s_empty = b.add_table("t", [], key="id", mode="replace").summary
        assert s_empty.removed == 1
        with b.catalog.read() as rev:
            assert rev.relations["t"].schema == (("id", "BIGINT"), ("val", "BIGINT"))
            assert rev.relations["t"].parts == ()

        # policy="files" with mode="replace" still rejects extra columns.
        b.core.write_files("f_rel", [{"file": "a.txt", "sha256": "abc"}], mode="replace")
        with pytest.raises(LaceleafError) as exc_files:
            b.core.write_files("f_rel", [{"file": "a.txt", "sha256": "abc", "extra": "nope"}], mode="replace")
        assert exc_files.value.code == "columns_differ"
    finally:
        b.close()


def test_add_table_replace_dependent_view_refresh_and_atomic_rollback(tmp_path: Path) -> None:
    """#9827: SELECT * views pick up new columns; broken UNION ALL / ambiguous JOIN views roll back atomically."""
    b = laceleaf.open(tmp_path / "b", create=True)
    try:
        b.add_table("a", [{"id": 1, "val": "x"}], key="id")
        b.add_table("b_tbl", [{"id": 1, "val": "y"}], key="id")

        # Chained SELECT * views pick up additive columns cleanly.
        b.save_view("v_star", "SELECT * FROM a")
        b.save_view("v_star_child", "SELECT * FROM v_star")

        b.add_table("a", [{"id": 1, "val": "x", "extra": 42}], key="id", mode="replace")
        assert b.sql("SELECT id, val, extra FROM v_star").fetchall() == [(1, "x", 42)]
        assert b.sql("SELECT id, val, extra FROM v_star_child").fetchall() == [(1, "x", 42)]
        with b.catalog.read() as rev:
            assert "extra" in dict(rev.relations["v_star"].schema)
            assert "extra" in dict(rev.relations["v_star_child"].schema)

        # UNION ALL view over matching tables breaks if one side adds a column -> atomic rollback.
        b.add_table("u1", [{"id": 1, "val": "p"}], key="id")
        b.add_table("u2", [{"id": 2, "val": "q"}], key="id")
        b.save_view("v_union", "SELECT * FROM u1 UNION ALL SELECT * FROM u2")

        with pytest.raises(LaceleafError) as exc_union:
            b.add_table("u1", [{"id": 1, "val": "p", "extra": 99}], key="id", mode="replace")
        assert exc_union.value.code == "invalid_sql"
        with b.catalog.read() as rev:
            assert rev.relations["u1"].schema == (("id", "BIGINT"), ("val", "VARCHAR"))
        assert b.sql("SELECT id, val FROM v_union ORDER BY id").fetchall() == [(1, "p"), (2, "q")]

        # Ambiguous unqualified JOIN column breaks if the joined table adds a same-named column -> atomic rollback.
        b.add_table("j1", [{"id": 1, "shared": "left"}], key="id")
        b.add_table("j2", [{"id": 1, "other": "right"}], key="id")
        b.save_view("v_join", "SELECT j1.id, shared, other FROM j1 JOIN j2 ON j1.id = j2.id")

        with pytest.raises(LaceleafError) as exc_join:
            b.add_table("j2", [{"id": 1, "other": "right", "shared": "clash"}], key="id", mode="replace")
        assert exc_join.value.code == "invalid_sql"
        with b.catalog.read() as rev:
            assert rev.relations["j2"].schema == (("id", "BIGINT"), ("other", "VARCHAR"))
        assert b.sql("SELECT id, shared, other FROM v_join").fetchall() == [(1, "left", "right")]
    finally:
        b.close()


def test_add_table_replace_new_column_preserves_held_relation_snapshot(tmp_path: Path) -> None:
    """#9827 / #9912: a Relation held before additive replace keeps its original schema and rows."""
    b = laceleaf.open(tmp_path / "b", create=True)
    try:
        b.add_table(
            "items",
            [{"id": 1, "name": "alpha"}, {"id": 2, "name": "beta"}],
            key="id",
        )
        held = b["items"]

        b.add_table(
            "items",
            [
                {"id": 1, "name": "alpha_v2", "score": 100},
                {"id": 2, "name": "beta_v2", "score": 200},
            ],
            key="id",
            mode="replace",
        )
        fresh = b["items"]

        assert held.columns == ["unit_ref", "id", "name"]
        assert [(r["id"], r["name"]) for r in held.order("id").rows()] == [
            (1, "alpha"),
            (2, "beta"),
        ]
        assert fresh.columns == ["unit_ref", "id", "name", "score"]
        assert [(r["id"], r["name"], r["score"]) for r in fresh.order("id").rows()] == [
            (1, "alpha_v2", 100),
            (2, "beta_v2", 200),
        ]
    finally:
        b.close()


def test_add_table_replace_rejects_ragged_new_column_atomically_and_repeats_with_none(tmp_path: Path) -> None:
    """#9916: new ordinary columns must be spelled out on every row (with explicit None), and identical repeats succeed."""
    b = laceleaf.open(tmp_path / "b", create=True)
    try:
        b.add_table("items", [{"id": 1}, {"id": 2}], key="id")

        # Ragged new column fails atomically on the first replace (original schema and rows preserved).
        with pytest.raises(LaceleafError) as exc_ragged:
            b.add_table("items", [{"id": 1}, {"id": 2, "score": 42}], key="id", mode="replace")
        assert exc_ragged.value.code == "columns_differ"
        assert "score" in str(exc_ragged.value)
        with b.catalog.read() as rev:
            assert rev.relations["items"].schema == (("id", "BIGINT"),)
        assert b.sql("SELECT id FROM items ORDER BY id").fetchall() == [(1,), (2,)]

        # Explicit None succeeds on the first replace AND on an identical repeat.
        rows = [{"id": 1, "score": None}, {"id": 2, "score": 42}]
        b.add_table("items", rows, key="id", mode="replace")
        assert b.sql("SELECT id, score FROM items ORDER BY id").fetchall() == [(1, None), (2, 42)]
        b.add_table("items", rows, key="id", mode="replace")
        assert b.sql("SELECT id, score FROM items ORDER BY id").fetchall() == [(1, None), (2, 42)]
    finally:
        b.close()


def test_add_table_list_types_non_empty_empty_null_and_zero_rows(tmp_path: Path) -> None:
    """Bucket.add_table(types=...) accepts list[str], list[float], list[int], list[bool] across rows, [], None, and rows=[]."""
    b = laceleaf.open(tmp_path / "b", create=True)
    try:
        col_types = {
            "id": str,
            "tags": list[str],
            "scores": list[float],
            "nums": list[int],
            "flags": list[bool],
        }
        rows = [
            {"id": "r1", "tags": ["alpha", "beta"], "scores": [1.5, 2.0], "nums": [10, 20], "flags": [True, False]},
            {"id": "r2", "tags": [], "scores": [], "nums": [], "flags": []},
            {"id": "r3", "tags": None, "scores": None, "nums": None, "flags": None},
            {"id": "r4", "tags": ["only", None], "scores": [3, None], "nums": [7, None], "flags": [None, True]},
        ]
        s = b.add_table("items", rows, key="id", types=col_types).summary
        assert s.added == 4

        with b.catalog.read() as rev:
            assert dict(rev.relations["items"].schema) == {
                "id": "VARCHAR",
                "tags": "VARCHAR[]",
                "scores": "DOUBLE[]",
                "nums": "BIGINT[]",
                "flags": "BOOLEAN[]",
            }

        # Round-trip via .rows() and DuckDB typeof().
        got_rows = b["items"].order("id").rows()
        assert [(r["id"], r["tags"], r["scores"], r["nums"], r["flags"]) for r in got_rows] == [
            ("r1", ["alpha", "beta"], [1.5, 2.0], [10, 20], [True, False]),
            ("r2", [], [], [], []),
            ("r3", None, None, None, None),
            ("r4", ["only", None], [3.0, None], [7, None], [None, True]),
        ]
        sql_types = b.sql(
            "SELECT typeof(tags), typeof(scores), typeof(nums), typeof(flags) FROM items WHERE id = 'r1'"
        ).fetchone()
        assert sql_types == ("VARCHAR[]", "DOUBLE[]", "BIGINT[]", "BOOLEAN[]")

        # 0-row empty table preserves exact list column types and accepts later appends.
        s_empty = b.add_table("empty_lists", [], key="id", types=col_types).summary
        assert s_empty.added == 0
        with b.catalog.read() as rev:
            assert dict(rev.relations["empty_lists"].schema) == {
                "id": "VARCHAR",
                "tags": "VARCHAR[]",
                "scores": "DOUBLE[]",
                "nums": "BIGINT[]",
                "flags": "BOOLEAN[]",
            }
        assert b.add_table("empty_lists", rows[:2], key="id", mode="append").summary.added == 2
        assert b["empty_lists"].order("id").rows()[0]["nums"] == [10, 20]

        # All-empty-list and all-None initial rows preserve declared non-VARCHAR element types (not VARCHAR[] / "NULL").
        b.add_table(
            "all_empty",
            [{"id": "a", "nums": [], "flags": None}],
            key="id",
            types={"id": str, "nums": list[int], "flags": list[bool]},
        )
        with b.catalog.read() as rev:
            assert dict(rev.relations["all_empty"].schema) == {
                "id": "VARCHAR",
                "nums": "BIGINT[]",
                "flags": "BOOLEAN[]",
            }
        b.add_table("all_empty", [{"id": "b", "nums": [1, 2], "flags": [False]}], key="id", mode="append")
        assert b.sql("SELECT id, nums, flags FROM all_empty ORDER BY id").fetchall() == [
            ("a", [], None),
            ("b", [1, 2], [False]),
        ]
    finally:
        b.close()


def test_add_table_list_types_append_replace_and_additive_column(tmp_path: Path) -> None:
    """mode='append' and mode='replace' (including additive list[str] column) preserve list schemas and round-trip cleanly."""
    b = laceleaf.open(tmp_path / "b", create=True)
    try:
        b.add_table("docs", [{"id": "1", "title": "first"}], key="id")

        # Additive list[str] column via mode="replace".
        s_rep = b.add_table(
            "docs",
            [
                {"id": "1", "title": "first", "tags": ["a", "b"]},
                {"id": "2", "title": "second", "tags": []},
            ],
            key="id",
            mode="replace",
            types={"tags": list[str]},
        ).summary
        assert (s_rep.added, s_rep.changed) == (1, 1)
        assert b.sql("SELECT typeof(tags) FROM docs LIMIT 1").fetchone() == ("VARCHAR[]",)

        # mode="append" works both with and without repeating types=.
        b.add_table(
            "docs",
            [{"id": "3", "title": "third", "tags": ["c"]}],
            key="id",
            mode="append",
            types={"tags": list[str]},
        )
        b.add_table(
            "docs",
            [{"id": "4", "title": "fourth", "tags": None}],
            key="id",
            mode="append",
        )
        assert [(r["id"], r["tags"]) for r in b["docs"].order("id").rows()] == [
            ("1", ["a", "b"]),
            ("2", []),
            ("3", ["c"]),
            ("4", None),
        ]

        # Conflicting list element type on append or replace is refused with type_mismatch.
        with pytest.raises(LaceleafError) as exc_app:
            b.add_table(
                "docs",
                [{"id": "5", "title": "fifth", "tags": [1, 2]}],
                key="id",
                mode="append",
                types={"tags": list[int]},
            )
        assert exc_app.value.code == "type_mismatch"

        with pytest.raises(LaceleafError) as exc_rep:
            b.add_table(
                "docs",
                [{"id": "1", "title": "first", "tags": [1, 2]}],
                key="id",
                mode="replace",
                types={"tags": list[int]},
            )
        assert exc_rep.value.code == "type_mismatch"
    finally:
        b.close()


def test_add_table_optional_typing_list_extended_types_and_rejections(tmp_path: Path) -> None:
    """Supports T | None, Optional[list[T]], typing.List[T], nested lists, bytes/date/datetime lists, and rejects invalid specs."""
    from collections.abc import Sequence
    from typing import Any, List, Optional  # noqa: UP035

    import pyarrow as pa

    b = laceleaf.open(tmp_path / "b", create=True)
    try:
        src = tmp_path / "note.txt"
        src.write_text("hello world", encoding="utf-8")
        b.add_files("files", [src])
        f_ref = b["files"].rows()[0]["unit_ref"]
        c1 = b.cite(f_ref, start=0, end=5)

        b.add_table(
            "rich",
            [
                {
                    "id": "1",
                    "union_tags": ["x"],
                    "opt_tags": None,
                    "typing_tags": ("y", "z"),
                    "seq_nums": [1, 2],
                    "blobs": [b"hi", bytearray(b"ok")],
                    "dates": [datetime.date(2026, 1, 2)],
                    "times": [datetime.time(9, 30)],
                    "timestamps": [datetime.datetime(2026, 1, 2, 9, 30)],
                    "nested": [["a", "b"], []],
                    "arrow_list": ["p", "q"],
                    "cites": [c1],
                },
                {
                    "id": "2",
                    "union_tags": None,
                    "opt_tags": ["m"],
                    "typing_tags": [],
                    "seq_nums": [],
                    "blobs": [],
                    "dates": [],
                    "times": [],
                    "timestamps": [],
                    "nested": None,
                    "arrow_list": None,
                    "cites": None,
                },
            ],
            key="id",
            types={
                "id": str | None,
                "union_tags": list[str] | None,
                "opt_tags": Optional[list[str]],  # noqa: UP045
                "typing_tags": List[str],  # noqa: UP006
                "seq_nums": Sequence[int],
                "blobs": list[bytes],
                "dates": list[datetime.date],
                "times": list[datetime.time],
                "timestamps": list[datetime.datetime],
                "nested": list[list[str]],
                "arrow_list": pa.list_(pa.string()),
                "cites": list[laceleaf.Citation] | None,
            },
        )
        with b.catalog.read() as rev:
            assert dict(rev.relations["rich"].schema) == {
                "id": "VARCHAR",
                "union_tags": "VARCHAR[]",
                "opt_tags": "VARCHAR[]",
                "typing_tags": "VARCHAR[]",
                "seq_nums": "BIGINT[]",
                "blobs": "BLOB[]",
                "dates": "DATE[]",
                "times": "TIME[]",
                "timestamps": "TIMESTAMP[]",
                "nested": "VARCHAR[][]",
                "arrow_list": "VARCHAR[]",
                "cites": "VARCHAR[]",
            }
            assert rev.relations["rich"].cite_columns == ("cites",)

        r1, r2 = b["rich"].order("id").rows()
        assert r1["union_tags"] == ["x"]
        assert r1["opt_tags"] is None
        assert r1["typing_tags"] == ["y", "z"]
        assert r1["blobs"] == [b"hi", b"ok"]
        assert r1["dates"] == [datetime.date(2026, 1, 2)]
        assert r1["times"] == [datetime.time(9, 30)]
        assert r1["timestamps"] == [datetime.datetime(2026, 1, 2, 9, 30)]
        assert r1["nested"] == [["a", "b"], []]
        assert r1["arrow_list"] == ["p", "q"]
        assert len(r1["cites"]) == 1 and r1["cites"][0].quote == "hello"
        assert r2["opt_tags"] == ["m"]
        assert r2["cites"] is None

        # CSV input with list[str] / list[int] parses cleanly.
        csv_path = tmp_path / "lists.csv"
        csv_path.write_text('id,tags,nums\n1,"[a, b]","[1, 2]"\n2,"[]","[]"\n3,,\n', encoding="utf-8")
        b.add_table("from_csv", csv_path, key="id", types={"id": str, "tags": list[str], "nums": list[int]})
        assert b.sql("SELECT id, tags, nums FROM from_csv ORDER BY id").fetchall() == [
            ("1", ["a", "b"], [1, 2]),
            ("2", [], []),
            ("3", None, None),
        ]

        # Runtime value mismatches on list columns raise type_mismatch (not silent coercion or iteration over str).
        for bad_rows, bad_types in [
            ([{"id": "1", "tags": "not_a_list"}], {"id": str, "tags": list[str]}),
            ([{"id": "1", "nums": [1, 2.5]}], {"id": str, "nums": list[int]}),
            ([{"id": "1", "nums": [True]}], {"id": str, "nums": list[int]}),
            ([{"id": "1", "scores": ["bad"]}], {"id": str, "scores": list[float]}),
        ]:
            with pytest.raises(LaceleafError) as exc_val:
                b.add_table("bad_vals", bad_rows, key="id", types=bad_types)
            assert exc_val.value.code == "type_mismatch"

        # Citation object inside a non-citation list[str] column is still rejected (not stringified).
        with pytest.raises(LaceleafError) as exc_cite_in_list:
            b.add_table("bad_cite_list", [{"id": "1", "tags": [c1]}], key="id", types={"id": str, "tags": list[str]})
        assert exc_cite_in_list.value.code == "invalid_argument"

        # Unsupported type specs raise invalid_argument.
        invalid_specs: list[Any] = [
            list,
            List,  # noqa: UP006
            Sequence,
            list[object],
            list[dict],  # type: ignore[type-arg]
            list[Any],
            list[list],  # type: ignore[type-arg]
            list[str | int],
            str | int,
            None,
            type(None),
            list[None],
            list[list[laceleaf.Citation]],
        ]
        for bad_spec in invalid_specs:
            with pytest.raises(LaceleafError) as exc_bad:
                b.add_table("bad_spec", [{"id": "1", "x": []}], key="id", types={"x": bad_spec})
            assert exc_bad.value.code == "invalid_argument", f"expected invalid_argument for {bad_spec!r}"
    finally:
        b.close()


def test_add_table_arrow_string_extension_type_round_trip(tmp_path: Path) -> None:
    """#10295: Arrow tables with unhashable string-backed pa.ExtensionType infer VARCHAR and round-trip cleanly."""
    import pyarrow as pa

    class _TagExtType(pa.ExtensionType):  # type: ignore[misc]
        def __init__(self) -> None:
            super().__init__(pa.string(), "laceleaf.test.tag")

        def __arrow_ext_serialize__(self) -> bytes:
            return b""

        @classmethod
        def __arrow_ext_deserialize__(cls, storage_type: pa.DataType, serialized: bytes) -> _TagExtType:
            return cls()

    ext_type = _TagExtType()
    with pytest.raises(TypeError):
        hash(ext_type)

    arr = pa.ExtensionArray.from_storage(ext_type, pa.array(["alpha", "beta", None], type=pa.string()))
    tbl = pa.table({"id": [1, 2, 3], "tag": arr})

    b = laceleaf.open(tmp_path / "b", create=True)
    try:
        s = b.add_table("ext_items", tbl, key="id").summary
        assert s.added == 3
        with b.catalog.read() as rev:
            assert dict(rev.relations["ext_items"].schema) == {"id": "BIGINT", "tag": "VARCHAR"}
        assert [(r["id"], r["tag"]) for r in b["ext_items"].order("id").rows()] == [
            (1, "alpha"),
            (2, "beta"),
            (3, None),
        ]
    finally:
        b.close()


def test_declared_type_aliases_match_the_stored_type(tmp_path: Path) -> None:
    b = laceleaf.open(tmp_path / "b", create=True)
    b.add_table("t", [{"id": 1, "n": 5}], key="id")
    b.add_table("t", [{"id": 2, "n": 6}], key="id", types={"n": "INT8"})
    b.add_table("t", [{"id": 3, "n": 7}], key="id", types={"n": "bigint"})
    assert b.sql("SELECT id, n FROM t ORDER BY id").fetchall() == [(1, 5), (2, 6), (3, 7)]
    with pytest.raises(LaceleafError) as err:
        b.add_table("t", [{"id": 4, "n": 8}], key="id", types={"n": "INT4"})
    assert err.value.code == "type_mismatch"
    with pytest.raises(LaceleafError) as err:
        b.add_table("t", [{"id": 5, "n": 9}], key="id", types={"n": "no such type"})
    assert err.value.code == "invalid_argument"


def test_tz_timestamp_table_takes_its_own_rows_back_without_inference(tmp_path: Path) -> None:
    import pyarrow as pa

    b = laceleaf.open(tmp_path / "b", create=True)
    when = datetime.datetime(2020, 1, 1, tzinfo=datetime.UTC)
    b.add_table("z", pa.table({"id": [1], "ts": pa.array([when], pa.timestamp("us", tz="UTC"))}), key="id")
    b.add_table("z", b.sql("SELECT 2::BIGINT AS id, ts FROM z"), key="id", infer_types=False)
    assert [r[0] for r in b.sql("SELECT ts = TIMESTAMPTZ '2020-01-01 00:00:00+00' FROM z ORDER BY id").fetchall()] \
        == [True, True]


def test_arrow_unsigned_binary_and_time_columns_keep_their_types(tmp_path: Path) -> None:
    import pyarrow as pa

    b = laceleaf.open(tmp_path / "b", create=True)
    tbl = pa.table({
        "id": [1],
        "u8": pa.array([7], pa.uint8()),
        "u64": pa.array([2**63 + 1], pa.uint64()),
        "bl": pa.array([b"\x00x"], pa.binary()),
        "t": pa.array([datetime.time(9, 30)], pa.time64("us")),
    })
    b.add_table("u", tbl, key="id")
    types = dict(b.sql("SELECT column_name, column_type FROM (DESCRIBE u)").fetchall())
    assert (types["u8"], types["u64"], types["bl"], types["t"]) == ("UTINYINT", "UBIGINT", "BLOB", "TIME")
    assert b.sql("SELECT u8, u64, bl, t FROM u").fetchone() == (7, 2**63 + 1, b"\x00x", datetime.time(9, 30))


@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
def test_duration_columns_are_refused_before_anything_is_written(tmp_path: Path, unit: str) -> None:
    import pyarrow as pa

    path = tmp_path / "b"
    span = datetime.timedelta(seconds=90)
    with laceleaf.open(path, create=True) as b:
        for name, col in (
            ("flat", pa.array([span], pa.duration(unit))),
            ("nested", pa.array([[span]], pa.list_(pa.duration(unit)))),
            ("inner", pa.array([{"d": span}], pa.struct([("d", pa.duration(unit))]))),
        ):
            with pytest.raises(LaceleafError, match="cannot store") as err:
                b.add_table(name, pa.table({"id": [1], "d": col}), key="id")
            assert err.value.code == "invalid_argument"
        with pytest.raises(LaceleafError, match="cannot store"):
            b.add_table("rel", b.sql("SELECT 1 AS id, INTERVAL 90 SECOND AS d"), key="id")
        with pytest.raises(LaceleafError, match="cannot store"):
            b.add_table("declared", [{"id": 1, "d": "90 seconds"}], key="id", types={"d": "INTERVAL"})
        assert b.names() == {}
        b.add_table("t", pa.table({"id": [1], "secs": [90.0]}), key="id")
    with laceleaf.open(path) as b:
        with pytest.raises(LaceleafError, match="cannot store"):
            b.add_table("t", pa.table({"id": [2], "secs": [1.0], "d": pa.array([span], pa.duration(unit))}), key="id")
        b.add_table("t", pa.table({"id": [2], "secs": [span.total_seconds()]}), key="id")   # the suggested fix
        assert b.names() == {"t": "table"}
        assert b.sql("SELECT id, secs FROM t ORDER BY id").fetchall() == [(1, 90.0), (2, 90.0)]


def test_struct_field_named_like_interval_is_storable(b):
    table = pa.table({"id": [1], "s": pa.array([{"pay interval days": 30}], pa.struct([("pay interval days", pa.int64())]))})
    b.add_table("pay", table, key="id")
    assert b.sql('SELECT s."pay interval days" FROM pay').fetchall() == [(30,)]


def test_map_of_durations_is_refused(b):
    table = pa.table({"id": [1], "m": pa.array([[("a", 2)]], pa.map_(pa.string(), pa.duration("s")))})
    with pytest.raises(LaceleafError, match="cannot store"):
        b.add_table("m", table, key="id")
    assert "m" not in b.names()
