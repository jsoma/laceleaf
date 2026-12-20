"""Column types inferred from a CSV: leading zeros, 64-bit overflow and money text survive, and any column can be cited."""
from __future__ import annotations

import datetime
from pathlib import Path
from typing import Any

import laceleaf


def test_csv_default_type_inference_preserves_leading_zero_keys_and_cites_any_column(tmp_path: Path) -> None:
    csv_path = tmp_path / "payments.csv"
    csv_path.write_text(
        "id,zip_code,amount,rate,paid_at,approved,agency\n"
        "00123,02138,186400,12.5,2026-01-09,true, Public Works \n"
        "123,10001,74250,0.75,2026-01-16,false,Parks Dept\n",
        encoding="utf-8",
    )
    b = laceleaf.open(tmp_path / "b", create=True)
    b.add_table("payments", csv_path, key="id")

    # 00123 and 123 survive as TWO distinct VARCHAR keys; zip_code preserves leading zero.
    ids = [r[0] for r in b.sql("SELECT id FROM payments ORDER BY id").fetchall()]
    assert ids == ["00123", "123"]
    zips = [r[0] for r in b.sql("SELECT zip_code FROM payments ORDER BY id").fetchall()]
    assert zips == ["02138", "10001"]
    # Whitespace on text column is preserved verbatim.
    ag = b.sql("SELECT agency FROM payments WHERE id = '00123'").fetchone()[0]
    assert ag == " Public Works "

    # Numeric, float, date, and bool columns are inferred automatically without types=.
    total_amt, max_date, n_true, total_rate = b.sql(
        "SELECT sum(amount), max(paid_at), count(*) FILTER (WHERE approved), sum(rate) FROM payments"
    ).fetchone()
    assert total_amt == 260650
    assert max_date == datetime.date(2026, 1, 16)
    assert n_true == 1
    assert abs(total_rate - 13.25) < 1e-9

    # Any column (int, float, date, bool, Decimal) can be cited and read back cleanly via b.read().
    @laceleaf.tool(
        columns={
            "amt_cite": laceleaf.Citation,
            "date_cite": laceleaf.Citation,
            "year_cite": laceleaf.Citation,
            "bool_cite": laceleaf.Citation,
        }
    )
    def cite_typed(row: laceleaf.Row) -> dict[str, Any]:
        return {
            "amt_cite": row.cite(field="amount"),
            "date_cite": row.cite(field="paid_at"),
            "year_cite": row.cite("2026", field="paid_at"),
            "bool_cite": row.cite(field="approved"),
        }

    b["payments"].run(cite_typed, into="typed_cites", strict=True)
    rec = b.sql("SELECT amt_cite, date_cite, year_cite, bool_cite FROM typed_cites WHERE id = '00123'").fetchone()
    assert b.read(rec[0]).quote == "186400"
    assert b.read(rec[1]).quote == "2026-01-09"
    assert b.read(rec[2]).quote == "2026"
    assert b.read(rec[3]).quote == "True"
    b.close()


def test_csv_lossless_text_option_and_original_amount_formatting_citation(tmp_path: Path) -> None:
    csv_path = tmp_path / "formatted.csv"
    csv_path.write_text(
        "id,amount_exact,amount_currency\n"
        "00123,186400.50,\"$1,250.00\"\n"
        "123,74250.00,\"$900.00\"\n",
        encoding="utf-8",
    )
    b = laceleaf.open(tmp_path / "b", create=True)
    b.add_table("raw_payments", csv_path, key="id", infer_types=False)

    # Every column remains lossless VARCHAR preserving trailing zeros and currency formatting.
    row_vals = b.sql(
        "SELECT id, amount_exact, amount_currency FROM raw_payments ORDER BY id"
    ).fetchall()
    assert row_vals == [
        ("00123", "186400.50", "$1,250.00"),
        ("123", "74250.00", "$900.00"),
    ]

    @laceleaf.tool(columns={"exact_cite": laceleaf.Citation, "currency_cite": laceleaf.Citation})
    def cite_formatted(row: laceleaf.Row) -> dict[str, Any]:
        return {
            "exact_cite": row.cite(field="amount_exact"),
            "currency_cite": row.cite(field="amount_currency"),
        }

    b["raw_payments"].run(cite_formatted, into="fmt_cites", strict=True)
    exact_ref, curr_ref = b.sql(
        "SELECT exact_cite, currency_cite FROM fmt_cites WHERE id = '00123'"
    ).fetchone()
    assert b.read(exact_ref).quote == "186400.50"
    assert b.read(curr_ref).quote == "$1,250.00"
    b.close()


def test_csv_parse_time_str_override_and_lossless_mode_keep_large_ids_distinct(tmp_path: Path) -> None:
    """Parse-time types={'id': str} and infer_types=False keep overflowing 64-bit IDs distinct together and across replace."""
    csv_both = tmp_path / "big_ids.csv"
    csv_both.write_text(
        "id,label\n"
        "9223372036854775808,first\n"
        "9223372036854775809,second\n",
        encoding="utf-8",
    )
    b = laceleaf.open(tmp_path / "b1", create=True)
    b.add_table("items", csv_both, key="id", types={"id": str})
    assert b.sql("SELECT id, label FROM items ORDER BY id").fetchall() == [
        ("9223372036854775808", "first"),
        ("9223372036854775809", "second"),
    ]
    b.close()

    # Across successive replace imports with infer_types=False, 9223372036854775809 gets a fresh entity ID.
    csv_one = tmp_path / "one.csv"
    csv_one.write_text("id,label\n9223372036854775808,first\n", encoding="utf-8")
    csv_two = tmp_path / "two.csv"
    csv_two.write_text("id,label\n9223372036854775809,second\n", encoding="utf-8")
    b2 = laceleaf.open(tmp_path / "b2", create=True)
    b2.add_table("items", csv_one, key="id", infer_types=False)
    ref1 = b2.sql("SELECT unit_ref FROM items").fetchone()[0]
    b2.add_table("items", csv_two, key="id", mode="replace", infer_types=False)
    ref2 = b2.sql("SELECT unit_ref FROM items").fetchone()[0]
    assert ref1.rpartition(".")[0] != ref2.rpartition(".")[0]
    b2.close()


def test_rows_that_omit_a_column_store_null_for_it(tmp_path: Path) -> None:
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("sparse", [{"id": 1}, {"id": 2, "note": "seen"}], key="id")
        assert b.sql("SELECT id, note FROM sparse ORDER BY id").fetchall() == [(1, None), (2, "seen")]
