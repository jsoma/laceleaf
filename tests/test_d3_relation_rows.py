"""`Relation.rows()`: plain dicts whose citation columns hold `Citation` objects, or refs with `resolve_citations=False`."""
from __future__ import annotations

import contextlib
import dataclasses
import datetime
import tracemalloc
from decimal import Decimal
from pathlib import Path
from typing import Any

import pyarrow as pa
import pytest
from conftest import found_fields, make_pdf
from pydantic import BaseModel, Field

import laceleaf
import laceleaf_tools
from laceleaf.errors import LaceleafError


class Donation(BaseModel):
    donor: str
    date: str
    amount: float = Field(gt=0)


class SingleFieldNote(BaseModel):
    headline: str


def _cite_signature(cite: Any) -> Any:
    """Order-insensitive comparable signature for `Citation | list[Citation] | None` parity checks."""
    if isinstance(cite, list):
        return sorted((c.ref, c.label, c.quote, c.unit_ref, c.found_in) for c in cite)
    if isinstance(cite, laceleaf.Citation):
        return (cite.ref, cite.label, cite.quote, cite.unit_ref, cite.found_in)
    return cite


def test_plain_table_empty_relation_files_and_types(b: laceleaf.Bucket, tmp_path: Path) -> None:
    # Plain table with rich DuckDB/Arrow types (None, list, Decimal, date, timestamp) — no spurious "cite" key.
    b.add_table(
        "payments",
        pa.table(
            {
                "id": pa.array([1, 2], type=pa.int64()),
                "amount": pa.array([Decimal("12.50"), None], type=pa.decimal128(10, 2)),
                "paid_on": pa.array([datetime.date(2026, 1, 9), datetime.date(2026, 1, 10)], type=pa.date32()),
                "tags": pa.array([["a", "b"], []], type=pa.list_(pa.string())),
            }
        ),
        key="id",
    )
    rows = b["payments"].order("id").rows()
    assert len(rows) == 2
    assert all("cite" not in r for r in rows)
    assert rows[0]["id"] == 1
    assert rows[0]["amount"] == Decimal("12.50")
    assert rows[0]["paid_on"] == datetime.date(2026, 1, 9)
    assert rows[0]["tags"] == ["a", "b"]
    assert rows[1]["id"] == 2
    assert rows[1]["amount"] is None
    assert rows[1]["tags"] == []

    # Plain table that happens to have a user text column named "cite" does not crash.
    b.add_table("bib", [{"id": 1, "cite": "NYT 2024-05-01"}], key="id")
    bib_rows = b["bib"].rows()
    assert len(bib_rows) == 1
    assert bib_rows[0]["cite"] == "NYT 2024-05-01"

    # Empty relation returns [] with no errors.
    assert b["payments"].filter("id > 999").rows() == []
    assert b["payments"].filter("id > 999").rows(resolve_citations=False) == []

    # Files collection and pages splitter return plain dicts cleanly without inventing "cite".
    pdf = make_pdf(tmp_path / "memo.pdf", ["Page one", "Page two"])
    b.add_files("pdfs", [pdf])
    file_rows = b["pdfs"].rows()
    assert len(file_rows) == 1
    assert file_rows[0]["file"] == "memo.pdf"
    assert "cite" not in file_rows[0]

    page_rows = b.pages("pdfs").order("page").rows()
    assert [(r["file"], r["page"]) for r in page_rows] == [("memo.pdf", 1), ("memo.pdf", 2)]
    assert all("cite" not in r for r in page_rows)

    # Non-bool resolve_citations is rejected cleanly.
    for bad in (1, 0, "true", None):
        with pytest.raises(LaceleafError) as exc:
            b["payments"].rows(resolve_citations=bad)  # type: ignore[arg-type]
        assert exc.value.code == "invalid_argument"


def test_saved_layer_citation_shapes_and_run_result_parity(b: laceleaf.Bucket) -> None:
    b.add_table(
        "docs",
        [
            {"id": 1, "body": "Zero citations here"},
            {"id": 2, "body": "Single Alpha quote here"},
            {"id": 3, "body": "First Bravo and Second Charlie"},
        ],
        key="id",
    )

    # The default cite column is always a list: a single citation, a list, [] and no cite can mix in one layer.
    @laceleaf.tool(columns={"kind": str}, name="emit_varied")
    def emit_mixed(row: laceleaf.Row) -> dict[str, Any]:
        if row["id"] == 1:
            return {"kind": "zero"}
        if row["id"] == 2:
            return {"kind": "one", "cite": row.cite("Alpha", field="body")}
        return {"kind": "many", "cite": [row.cite("Bravo", field="body"), row.cite("Charlie", field="body")]}

    unsaved_mixed = {r["id"]: r for r in b["docs"].run(emit_mixed).rows}
    mixed_rows = b["docs"].run(emit_mixed, into="mixed", strict=True).order("id").rows()
    assert mixed_rows[0]["cite"] is None and unsaved_mixed[1]["cite"] is None
    assert [c.quote for c in mixed_rows[1]["cite"]] == ["Alpha"]
    assert b.read(mixed_rows[1]["cite"][0]) == mixed_rows[1]["cite"][0]
    assert _cite_signature(mixed_rows[1]["cite"]) == _cite_signature(unsaved_mixed[2]["cite"])
    assert [c.quote for c in mixed_rows[2]["cite"]] == ["Bravo", "Charlie"]
    raw_mixed = b["mixed"].order("id").rows(resolve_citations=False)
    assert [r["cite"] for r in raw_mixed] == [None, ["docs:2.0#body:7-12"], ["docs:3.0#body:6-11", "docs:3.0#body:23-30"]]

    # List shape: every row returns a list; an empty list stores NULL.
    @laceleaf.tool(columns={"kind": str})
    def emit_varied(row: laceleaf.Row) -> dict[str, Any]:
        if row["id"] == 1:
            return {"kind": "zero", "cite": []}
        if row["id"] == 2:
            return {"kind": "one", "cite": [row.cite("Alpha", field="body")]}
        return {
            "kind": "many",
            "cite": [
                row.cite("Bravo", field="body"),
                row.cite("Charlie", field="body"),
            ],
        }

    unsaved = b["docs"].run(emit_varied)
    saved_rel = b["docs"].run(emit_varied, into="varied", strict=True)

    # The declared citation column holds the list itself; the evidence view lists one row per citation.
    assert dict(zip(b["varied"].columns, map(str, b["varied"].types), strict=True))["cite"] == "VARCHAR[]"
    assert b.sql("SELECT cite FROM varied WHERE kind = 'many'").fetchone() == (
        ["docs:3.0#body:6-11", "docs:3.0#body:23-30"],
    )
    assert b.sql("SELECT cite FROM varied WHERE kind = 'zero'").fetchone() == (None,)
    assert b.sql("SELECT count(*) FROM varied_evidence").fetchone() == (3,)

    unsaved_by_id = {r["id"]: r for r in unsaved.rows}
    saved_rows = saved_rel.order("id").rows()
    assert [r["id"] for r in saved_rows] == [1, 2, 3]

    # 0 citations -> None (NOT synthetic fallback), matching Preview
    assert saved_rows[0]["cite"] is None
    assert unsaved_by_id[1]["cite"] is None

    # A one-item list stays a one-item list[Citation], matching Preview
    assert isinstance(saved_rows[1]["cite"], list) and len(saved_rows[1]["cite"]) == 1
    assert saved_rows[1]["cite"][0].quote == "Alpha"
    assert b.read(saved_rows[1]["cite"][0]) == saved_rows[1]["cite"][0]
    assert _cite_signature(saved_rows[1]["cite"]) == _cite_signature(unsaved_by_id[2]["cite"])

    # 2 unlabeled citations -> list[Citation], matching Preview
    assert isinstance(saved_rows[2]["cite"], list)
    assert len(saved_rows[2]["cite"]) == 2
    assert all(isinstance(c, laceleaf.Citation) for c in saved_rows[2]["cite"])
    assert {c.quote for c in saved_rows[2]["cite"]} == {"Bravo", "Charlie"}
    assert _cite_signature(saved_rows[2]["cite"]) == _cite_signature(unsaved_by_id[3]["cite"])

    # resolve_citations=False returns raw ref strings / None with zero Citation objects
    raw_rows = b["varied"].order("id").rows(resolve_citations=False)
    assert raw_rows[0]["cite"] is None
    assert raw_rows[1]["cite"] == ["docs:2.0#body:7-12"]
    assert raw_rows[2]["cite"] == ["docs:3.0#body:6-11", "docs:3.0#body:23-30"]


def test_labeled_citations_from_extract_parity_with_run_result(b: laceleaf.Bucket) -> None:
    b.add_table(
        "articles",
        [
            {"id": 1, "body": "Acme PAC donated $500.00 on 2026-01-15."},
            {"id": 2, "body": "City Council Approved Budget."},
        ],
        key="id",
    )

    def donation_engine(_sys: str, _user: str) -> dict[str, Any]:
        return found_fields({
            "donor": {"value": "Acme PAC", "quote": "Acme PAC"},
            "date": {"value": "2026-01-15", "quote": "2026-01-15"},
            "amount": {"value": 500.0, "quote": "$500.00"},
        })

    def single_engine(_sys: str, _user: str) -> dict[str, Any]:
        return found_fields({"headline": {"value": "City Council Approved Budget", "quote": "City Council Approved Budget"}})

    laceleaf_tools.register_extractor("test_d3_rows_labeled_multi", donation_engine, version="1")
    laceleaf_tools.register_extractor("test_d3_rows_labeled_single", single_engine, version="1")
    try:
        multi_tool = laceleaf_tools.extract(schema=Donation, source="body", engine="test_d3_rows_labeled_multi")
        unsaved_multi = b["articles"].filter("id = 1").run(multi_tool)
        b["articles"].filter("id = 1").run(multi_tool, into="labeled_multi", strict=True)

        saved_multi = b["labeled_multi"].rows()
        assert len(saved_multi) == 1
        assert type(saved_multi[0]["cite"]) is type(unsaved_multi[0]["cite"])
        assert isinstance(saved_multi[0]["cite"], list)
        assert len(saved_multi[0]["cite"]) == 3
        assert {c.label for c in saved_multi[0]["cite"]} == {"donor", "date", "amount"}
        assert _cite_signature(saved_multi[0]["cite"]) == _cite_signature(unsaved_multi[0]["cite"])

        single_tool = laceleaf_tools.extract(schema=SingleFieldNote, source="body", engine="test_d3_rows_labeled_single")
        unsaved_single = b["articles"].filter("id = 2").run(single_tool)
        b["articles"].filter("id = 2").run(single_tool, into="labeled_single", strict=True)

        saved_single = b["labeled_single"].rows()
        assert len(saved_single) == 1
        assert type(saved_single[0]["cite"]) is type(unsaved_single[0]["cite"])
        assert isinstance(saved_single[0]["cite"], list)
        assert len(saved_single[0]["cite"]) == 1
        assert saved_single[0]["cite"][0].label == "headline"
        assert _cite_signature(saved_single[0]["cite"]) == _cite_signature(unsaved_single[0]["cite"])
    finally:
        laceleaf_tools.unregister_extractor("test_d3_rows_labeled_multi")
        laceleaf_tools.unregister_extractor("test_d3_rows_labeled_single")


def test_custom_citation_columns_resolved_and_raw(b: laceleaf.Bucket) -> None:
    b.add_table(
        "notes",
        [
            {"id": 1, "body": "Alpha clause and Beta clause"},
            {"id": 2, "body": "Only Gamma clause"},
        ],
        key="id",
    )

    @laceleaf.tool(columns={"tag": str, "primary_ref": laceleaf.Citation, "secondary_ref": laceleaf.Citation})
    def split_cites(row: laceleaf.Row) -> dict[str, Any]:
        if row["id"] == 1:
            return {
                "tag": "both",
                "primary_ref": row.cite("Alpha clause", field="body"),
                "secondary_ref": row.cite("Beta clause", field="body"),
            }
        return {
            "tag": "one",
            "primary_ref": row.cite("Gamma clause", field="body"),
            "secondary_ref": None,
        }

    unsaved = b["notes"].run(split_cites)
    b["notes"].run(split_cites, into="custom_cites", strict=True)

    rows = b["custom_cites"].order("id").rows()
    assert len(rows) == 2
    assert all("cite" not in r for r in rows)
    assert isinstance(rows[0]["primary_ref"], laceleaf.Citation)
    assert isinstance(rows[0]["secondary_ref"], laceleaf.Citation)
    assert rows[0]["primary_ref"].quote == "Alpha clause"
    assert rows[0]["secondary_ref"].quote == "Beta clause"
    assert isinstance(rows[1]["primary_ref"], laceleaf.Citation)
    assert rows[1]["primary_ref"].quote == "Gamma clause"
    assert rows[1]["secondary_ref"] is None

    # Parity with Preview
    unsaved_by_id = {r["id"]: r for r in unsaved.rows}
    assert _cite_signature(rows[0]["primary_ref"]) == _cite_signature(unsaved_by_id[1]["primary_ref"])
    assert _cite_signature(rows[0]["secondary_ref"]) == _cite_signature(unsaved_by_id[1]["secondary_ref"])
    assert _cite_signature(rows[1]["primary_ref"]) == _cite_signature(unsaved_by_id[2]["primary_ref"])
    assert rows[1]["secondary_ref"] is None and unsaved_by_id[2]["secondary_ref"] is None

    # resolve_citations=False keeps raw strings / None
    raw = b["custom_cites"].order("id").rows(resolve_citations=False)
    assert isinstance(raw[0]["primary_ref"], str)
    assert isinstance(raw[0]["secondary_ref"], str)
    assert isinstance(raw[1]["primary_ref"], str)
    assert raw[1]["secondary_ref"] is None


def test_filtered_ordered_limited_projected_sql_and_gone_citations(b: laceleaf.Bucket) -> None:
    b.add_table(
        "filings",
        [
            {"id": 1, "body": "Donor A gave $100 on Jan 1"},
            {"id": 2, "body": "Donor B gave $500 on Jan 2"},
            {"id": 3, "body": "Donor C gave $300 on Jan 3"},
            {"id": 4, "body": "Donor D gave $900 on Jan 4"},
        ],
        key="id",
    )

    @laceleaf.tool(columns={"donor": str, "amount": float})
    def parse_filing(row: laceleaf.Row) -> dict[str, Any]:
        body = str(row["body"])
        donor = body.split(" gave ")[0]
        amt = float(body.split("$")[1].split()[0])
        if row["id"] == 1:   # a one-item list: the layer's cite column is list-shaped for every row
            return {"donor": donor, "amount": amt, "cite": [row.cite(donor, field="body")]}
        return {
            "donor": donor,
            "amount": amt,
            "cite": [
                row.cite(donor, field="body", label="donor"),
                row.cite(f"${int(amt)}", field="body", label="amount"),
            ],
        }

    b["filings"].run(parse_filing, into="ledger", strict=True)

    # Filter + order + limit preserves exact order and resolves multi-citations
    top2 = b["ledger"].filter("amount >= 300").order("amount DESC").limit(2).rows()
    assert [(r["donor"], r["amount"]) for r in top2] == [("Donor D", 900.0), ("Donor B", 500.0)]
    assert all(isinstance(r["cite"], list) and len(r["cite"]) == 2 for r in top2)
    assert {c.quote for c in top2[0]["cite"]} == {"Donor D", "$900"}
    assert {c.quote for c in top2[1]["cite"]} == {"Donor B", "$500"}

    # Projection without unit_ref and without cite -> plain dicts, no bogus cite key
    proj_plain = b["ledger"].order("id").project("donor, amount").rows()
    assert proj_plain == [
        {"donor": "Donor A", "amount": 100.0},
        {"donor": "Donor B", "amount": 500.0},
        {"donor": "Donor C", "amount": 300.0},
        {"donor": "Donor D", "amount": 900.0},
    ]

    # Projection without unit_ref, WITH cite -> the declared column's list resolves wherever it is selected
    proj_cite = b["ledger"].order("id").project("donor, cite").rows()
    assert [c.quote for c in proj_cite[0]["cite"]] == ["Donor A"]
    assert [(c.label, c.quote) for c in proj_cite[1]["cite"]] == [("donor", "Donor B"), ("amount", "$500")]

    # Custom SQL join resolves the selected citation column, single- and multi-item lists alike
    joined_single = b.sql(
        "SELECT l.unit_ref, l.donor, l.amount, l.cite, f.body "
        "FROM ledger l JOIN filings f ON f.unit_ref = l.input_unit_ref "
        "WHERE l.amount = 100"
    ).rows()
    assert len(joined_single) == 1
    assert joined_single[0]["donor"] == "Donor A"
    assert [c.quote for c in joined_single[0]["cite"]] == ["Donor A"]

    joined_multi = b.sql(
        "SELECT l.unit_ref, l.donor, l.amount, l.cite, f.body "
        "FROM ledger l JOIN filings f ON f.unit_ref = l.input_unit_ref "
        "WHERE l.amount = 300"
    ).rows()
    assert len(joined_multi) == 1
    assert joined_multi[0]["donor"] == "Donor C"
    assert {c.quote for c in joined_multi[0]["cite"]} == {"Donor C", "$300"}

    # Evidence relation and SQL citations view resolve the `cite` column
    ev_rows = b["ledger"].evidence.rows()
    assert len(ev_rows) == 7
    assert all(isinstance(r["cite"], laceleaf.Citation) for r in ev_rows)

    sql_cites_rows = b.sql("SELECT cite, label, quote FROM citations").rows()
    assert len(sql_cites_rows) == 7
    assert all(isinstance(r["cite"], laceleaf.Citation) and r["cite"].quote == r["quote"] for r in sql_cites_rows)
    # With `unit_ref` selected, rows() reads citation columns from the relation that unit_ref names: here the
    # cited `filings` rows, a table with no declared citation columns, so `cite` stays a ref string that b.read opens.
    star_rows = b.sql("SELECT * FROM citations").rows()
    assert len(star_rows) == 7
    assert all(isinstance(r["cite"], str) and b.read(r["cite"]).quote == r["quote"] for r in star_rows)

    # Gone citation ref (source row replaced) gracefully stays as raw string without crashing
    old_cite = proj_cite[0]["cite"][0].ref
    b.add_table("filings", [{"id": 1, "body": "Rewritten row 1"}], key="id")
    with pytest.raises(LaceleafError) as exc_gone:
        b.read(old_cite)
    assert exc_gone.value.code == "gone"
    gone_rows = b.sql("SELECT ? AS cite", params=[old_cite]).rows()
    assert gone_rows == [{"cite": old_cite}]


def test_root_and_project_recipes_rows(b: laceleaf.Bucket, tmp_path: Path) -> None:
    pdf_a = make_pdf(tmp_path / "a.pdf", ["Alpha Inc paid $1000"])
    pdf_b = make_pdf(tmp_path / "b.pdf", ["Beta LLC paid $2000"])
    b.add_files("files", [pdf_a, pdf_b])

    @laceleaf.tool(columns={"org": str, "amt": str})
    def find_payment(page: laceleaf.Page) -> dict[str, Any]:
        txt = page.text()
        org = "Alpha Inc" if "Alpha" in txt else "Beta LLC"
        amt = "$1000" if "$1000" in txt else "$2000"
        return {
            "org": org,
            "amt": amt,
            "cite": [
                page.cite(org, label="org"),
                page.cite(amt, label="amt"),
            ],
        }

    # Root and scoped project recipes: cold handles return [], refreshed handles resolve multi-citations
    b.define("payments", find_payment, over=b.pages("files"))
    desk = b.project("desk", files="SELECT 'a.pdf' AS file")
    desk.define("payments", find_payment, over=b.pages("files"))
    assert b["payments"].rows() == []
    assert desk["payments"].rows() == []

    b.refresh("payments")
    root_rows = b["payments"].order("file").rows()
    assert [(r["file"], r["org"], r["amt"]) for r in root_rows] == [
        ("a.pdf", "Alpha Inc", "$1000"),
        ("b.pdf", "Beta LLC", "$2000"),
    ]
    assert all(isinstance(r["cite"], list) and len(r["cite"]) == 2 for r in root_rows)
    assert {c.label for c in root_rows[0]["cite"]} == {"org", "amt"}
    assert root_rows[0]["cite"][0].page == 1

    # Scoped project recipe: both b["desk.payments"].rows() and desk["payments"].rows() work
    desk.refresh("payments")
    proj_rows_1 = b["desk.payments"].rows()
    proj_rows_2 = desk["payments"].rows()
    assert len(proj_rows_1) == 1 and len(proj_rows_2) == 1
    assert proj_rows_1[0]["org"] == "Alpha Inc"
    assert isinstance(proj_rows_1[0]["cite"], list) and len(proj_rows_1[0]["cite"]) == 2
    assert _cite_signature(proj_rows_1[0]["cite"]) == _cite_signature(proj_rows_2[0]["cite"])


def test_extract_multi_handoff_rows(b: laceleaf.Bucket, tmp_path: Path) -> None:
    pdf = make_pdf(
        tmp_path / "filings.pdf",
        [
            "Cover Page - Schedule A Summary",
            "Alice Smith 2024-01-05 $250.00",
            "Bob Jones 2024-02-01 $100.00\nCarol Lee 2024-02-02 $500.00",
        ],
    )
    b.add_files("filings", [pdf])

    def multi_engine(_sys: str, user_content: str) -> dict[str, Any]:
        if "Cover Page" in user_content:
            return {"items": []}
        if "Alice Smith" in user_content:
            return {
                "items": [
                    found_fields({
                        "donor": {"value": "Alice Smith", "quote": "Alice Smith"},
                        "date": {"value": "2024-01-05", "quote": "2024-01-05"},
                        "amount": {"value": 250.0, "quote": "$250.00"},
                    })
                ]
            }
        return {
            "items": [
                found_fields({
                    "donor": {"value": "Bob Jones", "quote": "Bob Jones"},
                    "date": {"value": "2024-02-01", "quote": "2024-02-01"},
                    "amount": {"value": 100.0, "quote": "$100.00"},
                }),
                found_fields({
                    "donor": {"value": "Carol Lee", "quote": "Carol Lee"},
                    "date": {"value": "2024-02-02", "quote": "2024-02-02"},
                    "amount": {"value": 500.0, "quote": "$500.00"},
                }),
            ]
        }

    laceleaf_tools.register_extractor("test_d3_rows_extract_multi", multi_engine, version="1")
    try:
        tool = laceleaf_tools.extract(
            schema=Donation,
            multi=True,
            key=("donor", "date"),
            engine="test_d3_rows_extract_multi",
        )
        unsaved = b.pages("filings").run(tool)
        b.pages("filings").run(tool, into="donations", strict=True)

        rows = b["donations"].order("page, donor").rows()
        assert [(r["page"], r["donor"], r["date"], r["amount"]) for r in rows] == [
            (2, "Alice Smith", "2024-01-05", 250.0),
            (3, "Bob Jones", "2024-02-01", 100.0),
            (3, "Carol Lee", "2024-02-02", 500.0),
        ]

        unsaved_by_donor = {r["donor"]: r for r in unsaved.rows}
        for row in rows:
            cites = row["cite"]
            assert isinstance(cites, list) and len(cites) == 3
            assert {c.label for c in cites} == {"donor", "date", "amount"}
            assert all(c.page == row["page"] for c in cites)
            assert cites[0].page_image().is_file()
            assert _cite_signature(cites) == _cite_signature(unsaved_by_donor[row["donor"]]["cite"])
    finally:
        laceleaf_tools.unregister_extractor("test_d3_rows_extract_multi")


def test_rows_batch_citation_resolution_zero_n_plus_1(
    b: laceleaf.Bucket,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """50 rows with 100 citations must resolve in O(1) queries with 0 calls to `Bucket.read()`."""
    b.add_table(
        "items",
        [{"id": i, "body": f"Alpha-{i:03d} and Beta-{i:03d}"} for i in range(50)],
        key="id",
    )

    @laceleaf.tool(columns={"tag": str})
    def cite_two(row: laceleaf.Row) -> dict[str, Any]:
        num = f"{int(row['id']):03d}"
        return {
            "tag": f"item-{num}",
            "cite": [
                row.cite(f"Alpha-{num}", field="body", label="a"),
                row.cite(f"Beta-{num}", field="body", label="b"),
            ],
        }

    b["items"].run(cite_two, into="many_cites", strict=True)

    # Also test 50 PDF page rows with 100 citations!
    pdf = make_pdf(tmp_path / "ledger.pdf", [f"Donor-{i:03d} paid ${100 + i}" for i in range(50)])
    b.add_files("pdfs", [pdf])

    @laceleaf.tool(columns={"p": int})
    def cite_page_two(page: laceleaf.Page) -> dict[str, Any]:
        idx = page.number - 1
        return {
            "p": page.number,
            "cite": [
                page.cite(f"Donor-{idx:03d}", label="donor"),
                page.cite(f"${100 + idx}", label="amount"),
            ],
        }

    b.pages("pdfs").run(cite_page_two, into="pdf_cites", strict=True)

    # Spy on Bucket.read() AND on DuckDB read cursor execute() calls.
    read_calls = 0
    orig_read = laceleaf.Bucket.read

    def spy_read(self: laceleaf.Bucket, ref: Any) -> Any:
        nonlocal read_calls
        read_calls += 1
        return orig_read(self, ref)

    monkeypatch.setattr(laceleaf.Bucket, "read", spy_read)

    exec_queries: list[str] = []
    real_cur = b.store.read_cursor()

    class _CountingCursor:
        def execute(self, sql: str, *args: Any, **kwargs: Any) -> Any:
            exec_queries.append(sql)
            return real_cur.execute(sql, *args, **kwargs)

        def __getattr__(self, name: str) -> Any:
            return getattr(real_cur, name)

    monkeypatch.setattr(b.store, "read_cursor", lambda: _CountingCursor())

    # 1. Table-backed 50 rows / 100 citations
    table_rows = b["many_cites"].order("id").rows()
    assert len(table_rows) == 50
    assert read_calls == 0
    assert len(exec_queries) <= 5, f"expected O(1) batch queries, got {len(exec_queries)}"
    assert all(isinstance(r["cite"], list) and len(r["cite"]) == 2 for r in table_rows)
    assert {c.quote for c in table_rows[0]["cite"]} == {"Alpha-000", "Beta-000"}
    assert {c.quote for c in table_rows[49]["cite"]} == {"Alpha-049", "Beta-049"}

    # 2. PDF-backed 50 rows / 100 citations
    exec_queries.clear()
    pdf_rows = b["pdf_cites"].order("p").rows()
    assert len(pdf_rows) == 50
    assert read_calls == 0
    assert len(exec_queries) <= 5, f"expected O(1) batch queries, got {len(exec_queries)}"
    assert all(isinstance(r["cite"], list) and len(r["cite"]) == 2 for r in pdf_rows)
    assert {c.quote for c in pdf_rows[0]["cite"]} == {"Donor-000", "$100"}
    assert {c.quote for c in pdf_rows[49]["cite"]} == {"Donor-049", "$149"}

    # 3. resolve_citations=False runs ZERO execute() calls on the read cursor
    exec_queries.clear()
    raw = b["many_cites"].order("id").rows(resolve_citations=False)
    assert len(raw) == 50
    assert read_calls == 0
    assert exec_queries == []


def test_refresh_returned_relations_preserve_recipe_citation_lineage(b: laceleaf.Bucket) -> None:
    """Relation returned by b.refresh() / proj.refresh() / rel.refresh() expands multi-cites."""
    b.add_table(
        "people",
        [
            {"id": 1, "body": "John Smith works at Acme"},
            {"id": 2, "body": "Jane Doe works at Beta"},
        ],
        key="id",
    )

    @laceleaf.tool(columns={"full_name": str})
    def extract_names(row: laceleaf.Row) -> dict[str, Any]:
        words = str(row["body"]).split()
        first, last = words[0], words[1]
        return {
            "full_name": f"{first} {last}",
            "cite": [
                row.cite(first, field="body", label="first"),
                row.cite(last, field="body", label="last"),
            ],
        }

    # Root recipe via b.refresh("names")["names"] and b["names"].refresh()
    b.define("names", extract_names, over="people")
    refreshed_root = b.refresh("names")["names"]
    root_from_refresh = refreshed_root.order("id").rows()
    root_from_getitem = b["names"].order("id").rows()
    assert len(root_from_refresh) == 2
    assert isinstance(root_from_refresh[0]["cite"], list) and len(root_from_refresh[0]["cite"]) == 2
    assert {c.quote for c in root_from_refresh[0]["cite"]} == {"John", "Smith"}
    assert _cite_signature(root_from_refresh[0]["cite"]) == _cite_signature(root_from_getitem[0]["cite"])

    rel_refreshed = b["names"].refresh().order("id").rows()
    assert isinstance(rel_refreshed[0]["cite"], list) and {c.quote for c in rel_refreshed[0]["cite"]} == {"John", "Smith"}

    # Project recipe via proj.refresh()["desk.names"]
    desk = b.project("desk")
    desk.define("names", extract_names, over="people", where="id = 1")
    refreshed_proj = desk.refresh("names")["desk.names"]
    proj_rows = refreshed_proj.rows()
    assert len(proj_rows) == 1
    assert isinstance(proj_rows[0]["cite"], list) and {c.quote for c in proj_rows[0]["cite"]} == {"John", "Smith"}


def test_lazy_search_and_limit_preserve_layer_citation_lineage_while_project_clears_it(b: laceleaf.Bucket) -> None:
    """rel.search(...).limit(1).rows() resolves multi-cites; a literal alias stays a string."""
    b.add_table(
        "people",
        [
            {"id": 1, "body": "John Smith works at Acme"},
            {"id": 2, "body": "Jane Doe works at Beta"},
        ],
        key="id",
    )

    @laceleaf.tool(columns={"body": str, "full_name": str})
    def extract_names(row: laceleaf.Row) -> dict[str, Any]:
        body = str(row["body"])
        words = body.split()
        first, last = words[0], words[1]
        return {
            "body": body,
            "full_name": f"{first} {last}",
            "cite": [
                row.cite(first, field="body", label="first"),
                row.cite(last, field="body", label="last"),
            ],
        }

    b["people"].run(extract_names, into="names", strict=True)
    rel = b["names"]

    # Direct search().rows()
    search_rows = rel.search("John", column="body").rows()
    assert len(search_rows) == 1
    assert isinstance(search_rows[0]["cite"], list) and {c.quote for c in search_rows[0]["cite"]} == {"John", "Smith"}

    # Deferred search().limit(1).rows() and search().filter(...).limit(1).rows()
    limited_rows = rel.search("John", column="body").limit(1).rows()
    assert len(limited_rows) == 1
    assert isinstance(limited_rows[0]["cite"], list) and {c.quote for c in limited_rows[0]["cite"]} == {"John", "Smith"}

    filtered_limited = rel.search("John", column="body").filter("id = 1").limit(1).rows()
    assert len(filtered_limited) == 1
    assert isinstance(filtered_limited[0]["cite"], list) and {c.quote for c in filtered_limited[0]["cite"]} == {
        "John",
        "Smith",
    }

    # Projection over search clears cite_layer lineage so literal alias is preserved
    proj_lit = rel.search("John", column="body").project("unit_ref, 'reviewed' AS cite").rows()
    assert len(proj_lit) == 1
    assert proj_lit[0]["cite"] == "reviewed"

    # A simple column projection over search keeps the declared citation column, which holds the list itself
    proj_simple = rel.search("John", column="body").project("unit_ref, cite").rows()
    assert len(proj_simple) == 1
    assert isinstance(proj_simple[0]["cite"], list)
    assert [(c.label, c.quote) for c in proj_simple[0]["cite"]] == [("first", "John"), ("last", "Smith")]


def test_rows_reads_each_cited_pdf_page_text_once(
    b: laceleaf.Bucket,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Many rows citing sub-spans of the same PDF pages extract each page's text once, not once per row."""
    words = [f"w{i:02d}" for i in range(20)]
    pdf = make_pdf(tmp_path / "bill.pdf", [" ".join(words), " ".join(w.upper() for w in words)])
    b.add_files("bills", [pdf])

    @laceleaf.tool(columns={"page": int, "word": int})
    def word_rows(f: Any) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for page in (1, 2):
            for i in range(len(words)):
                out.append({"page": page, "word": i, "cite": f.cite(page=page, start=4 * i, end=4 * i + 3)})
        return out

    b["bills"].run(word_rows, into="words", strict=True)
    expected = {
        (r[0], r[1]): b.read(r[2]) for r in b.sql("SELECT page, word, cite FROM words").fetchall()
    }

    from laceleaf.media import blobs

    page_reads: list[tuple[str, int]] = []
    real_page_text = blobs.pdf_page_text

    def counting_page_text(path: str, number: int) -> str:
        page_reads.append((path, number))
        return real_page_text(path, number)

    monkeypatch.setattr(blobs, "pdf_page_text", counting_page_text)
    rows = b["words"].project("page, word, cite").rows()

    assert len(rows) == 40
    assert len(page_reads) <= 2, f"expected one text read per cited page, got {len(page_reads)}"
    for row in rows:
        cite, want = row["cite"][0], expected[(row["page"], row["word"])]
        assert cite == want
        assert (cite.quote, cite.page, cite.text) == (want.quote, want.page, want.text)
    assert rows[0]["cite"][0].quote in {"w00", "W00"}


def test_rows_looks_up_stored_citations_in_one_query_past_a_thousand_refs(
    b: laceleaf.Bucket,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each scan of the citations view costs the same however few refs it matches, so rows() makes one."""
    count = 1100
    b.add_table("items", [{"id": i, "body": f"Item-{i:04d}"} for i in range(count)], key="id")

    @laceleaf.tool(columns={"n": int})
    def cite_body(row: laceleaf.Row) -> dict[str, Any]:
        return {"n": int(row["id"]), "cite": row.cite(str(row["body"]), field="body")}

    b["items"].run(cite_body, into="cited", strict=True)

    exec_queries: list[str] = []

    class _CountingCon:
        def __init__(self, con: Any) -> None:
            self._con = con

        def execute(self, sql: str, *args: Any, **kwargs: Any) -> Any:
            exec_queries.append(sql)
            return self._con.execute(sql, *args, **kwargs)

        def cursor(self) -> _CountingCon:
            return _CountingCon(self._con.cursor())

        def close(self) -> None:
            self._con.close()

        def __getattr__(self, name: str) -> Any:
            return getattr(self._con, name)

    # rows() resolves refs through citations.read_many, on the relation's held connection or a fresh read cursor.
    from laceleaf import citations

    real_read_many = citations.read_many
    real_read_cursor = b.core._read_cursor

    def counting_read_many(core: Any, refs: Any, **kwargs: Any) -> Any:
        if kwargs.get("con") is not None:
            kwargs["con"] = _CountingCon(kwargs["con"])
        return real_read_many(core, refs, **kwargs)

    @contextlib.contextmanager
    def counting_read_cursor(*args: Any, **kwargs: Any) -> Any:
        with real_read_cursor(*args, **kwargs) as con:
            yield _CountingCon(con)

    monkeypatch.setattr(citations, "read_many", counting_read_many)
    monkeypatch.setattr(b.core, "_read_cursor", counting_read_cursor)
    rows = b["cited"].project("n, cite").order("n").rows()

    assert [r["cite"][0].quote for r in rows] == [f"Item-{i:04d}" for i in range(count)]
    cite_queries = [sql for sql in exec_queries if "_laceleaf_citations" in sql or '"citations"' in sql]
    assert len(cite_queries) == 1, f"expected 1 citations query, got {len(cite_queries)}"


def test_rows_citation_resolution_does_not_retain_unrelated_large_columns(b: laceleaf.Bucket) -> None:
    """Batch unit lookups project only needed columns instead of retaining unrelated BLOBs across the batch."""
    count = 48
    b.add_table(
        "docs",
        [{"id": i, "body": "Alpha", "payload": bytes([i]) * 1048576} for i in range(count)],
        key="id",
    )
    urefs = [str(r[0]) for r in b.sql("SELECT unit_ref FROM docs ORDER BY id").fetchall()]
    cites = [b.cite(u, quote="Alpha", field="body") for u in urefs]
    b.add_table(
        "hits",
        [{"id": i, "cite": c} for i, c in enumerate(cites)],
        key="id",
        types={"cite": laceleaf.Citation},
    )

    was_tracing = tracemalloc.is_tracing()
    if was_tracing:
        tracemalloc.reset_peak()
    else:
        tracemalloc.start()
    try:
        rows = b["hits"].rows()
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        if not was_tracing:
            tracemalloc.stop()

    assert len(rows) == count
    rows_by_id = {int(r["id"]): r for r in rows}
    assert sorted(rows_by_id) == list(range(count))
    for i in range(count):
        cite = rows_by_id[i]["cite"]
        assert isinstance(cite, laceleaf.Citation)
        assert cite.unit_ref == urefs[i]
        assert cite.quote == "Alpha" and cite.text == "Alpha"
    assert peak_bytes < 8 * 1024 * 1024, f"expected peak traced memory < 8 MiB, got {peak_bytes / (1024 * 1024):.2f} MiB"


def test_rows_plugin_readable_against_full_row_memory_stays_bounded(b: laceleaf.Bucket) -> None:
    """Plugin locations with `readable_against` fetch full rows on demand per citation rather than preloading the batch."""

    @dataclasses.dataclass(frozen=True, slots=True)
    class _BlobCheckLoc:
        tag: str
        kind = "test_d3_blob_check_loc"
        version = 1

        def to_record(self) -> dict[str, Any]:
            return {"tag": self.tag}

        @classmethod
        def from_record(cls, data: dict[str, Any], version: int = 1) -> _BlobCheckLoc:
            assert version == 1
            return cls(str(data["tag"]))

    laceleaf.register_location(
        _BlobCheckLoc,
        readable_against=lambda loc, unit, is_files: (not is_files) and len(unit["payload"]) == 1048576,
    )
    try:
        count = 16
        b.add_table(
            "docs",
            [{"id": i, "body": "Alpha", "payload": bytes([i]) * 1048576} for i in range(count)],
            key="id",
        )
        urefs = [str(r[0]) for r in b.sql("SELECT unit_ref FROM docs ORDER BY id").fetchall()]
        cites = [b.cite(u, quote="Alpha", location=_BlobCheckLoc(f"tag-{i}")) for i, u in enumerate(urefs)]
        b.add_table(
            "hits",
            [{"id": i, "cite": c} for i, c in enumerate(cites)],
            key="id",
            types={"cite": laceleaf.Citation},
        )

        was_tracing = tracemalloc.is_tracing()
        if was_tracing:
            tracemalloc.reset_peak()
        else:
            tracemalloc.start()
        try:
            rows = b["hits"].rows()
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            if not was_tracing:
                tracemalloc.stop()

        assert len(rows) == count
        rows_by_id = {int(r["id"]): r for r in rows}
        for i in range(count):
            cite = rows_by_id[i]["cite"]
            assert isinstance(cite, laceleaf.Citation)
            assert isinstance(cite.location, _BlobCheckLoc) and cite.location.tag == f"tag-{i}"
        assert peak_bytes < 8 * 1024 * 1024, (
            f"expected bounded peak traced memory < 8 MiB, got {peak_bytes / (1024 * 1024):.2f} MiB"
        )
    finally:
        laceleaf.unregister_location("test_d3_blob_check_loc")


def test_rows_citation_resolution_groups_projections_by_column_set(b: laceleaf.Bucket) -> None:
    """Projected unit lookups group by `(relation, exact_cols)` so one row citing `payload` does not read it on other rows."""
    count = 48
    b.add_table(
        "docs",
        [
            {"id": i, "body": "Alpha", "payload": "Alpha" if i == 0 else "x" * 1048576}
            for i in range(count)
        ],
        key="id",
    )
    urefs = [str(r[0]) for r in b.sql("SELECT unit_ref FROM docs ORDER BY id").fetchall()]
    cites = [
        b.cite(urefs[i], quote="Alpha", field="payload" if i == 0 else "body")
        for i in range(count)
    ]
    b.add_table(
        "hits",
        [{"id": i, "cite": c} for i, c in enumerate(cites)],
        key="id",
        types={"cite": laceleaf.Citation},
    )

    was_tracing = tracemalloc.is_tracing()
    if was_tracing:
        tracemalloc.reset_peak()
    else:
        tracemalloc.start()
    try:
        rows = b["hits"].rows()
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        if not was_tracing:
            tracemalloc.stop()

    assert len(rows) == count
    rows_by_id = {int(r["id"]): r for r in rows}
    assert sorted(rows_by_id) == list(range(count))
    for i in range(count):
        cite = rows_by_id[i]["cite"]
        assert isinstance(cite, laceleaf.Citation)
        assert cite.unit_ref == urefs[i]
        assert cite.quote == "Alpha" and cite.text == "Alpha"
        assert isinstance(cite.location, laceleaf.TextSpan)
        assert cite.location.field == ("payload" if i == 0 else "body")
    assert peak_bytes < 8 * 1024 * 1024, (
        f"expected peak traced memory < 8 MiB, got {peak_bytes / (1024 * 1024):.2f} MiB"
    )

    # Same-row multi-column merge: citing both `body` and `payload` on id=0 merges columns ONLY for id=0.
    cite_body_0 = b.cite(urefs[0], quote="Alpha", field="body")
    b.add_table(
        "hits_both",
        [
            {"id": 0, "c1": cite_body_0, "c2": cites[0]},
            *({"id": i, "c1": cites[i], "c2": None} for i in range(1, count)),
        ],
        key="id",
        types={"c1": laceleaf.Citation, "c2": laceleaf.Citation},
    )

    was_tracing = tracemalloc.is_tracing()
    if was_tracing:
        tracemalloc.reset_peak()
    else:
        tracemalloc.start()
    try:
        both_rows = b["hits_both"].rows()
        _, peak_both_bytes = tracemalloc.get_traced_memory()
    finally:
        if not was_tracing:
            tracemalloc.stop()

    assert len(both_rows) == count
    both_by_id = {int(r["id"]): r for r in both_rows}
    assert isinstance(both_by_id[0]["c1"], laceleaf.Citation) and both_by_id[0]["c1"].location.field == "body"
    assert isinstance(both_by_id[0]["c2"], laceleaf.Citation) and both_by_id[0]["c2"].location.field == "payload"
    for i in range(1, count):
        assert isinstance(both_by_id[i]["c1"], laceleaf.Citation) and both_by_id[i]["c1"].location.field == "body"
        assert both_by_id[i]["c2"] is None
    assert peak_both_bytes < 8 * 1024 * 1024, (
        f"expected peak traced memory < 8 MiB on same-row merge, got {peak_both_bytes / (1024 * 1024):.2f} MiB"
    )


def test_relation_index_by_bool_is_not_the_row_hint(b: laceleaf.Bucket) -> None:
    b.add_table("t", [{"id": 1}], key="id")
    with pytest.raises(Exception) as exc:  # noqa: PT011 - duckdb's own error, not laceleaf's row hint
        b["t"][True]
    assert "rows()[True]" not in str(exc.value)


def test_rows_resolves_declared_and_sql_citation_columns_and_leaves_other_text(b: laceleaf.Bucket, tmp_path: Path) -> None:
    src = tmp_path / "memo.txt"
    src.write_text("Vendor: Euna Solutions awarded contract.", encoding="utf-8")
    b.add_files("files", [src])
    f_ref = b["files"].rows()[0]["unit_ref"]
    c = b.cite(f_ref, "Euna Solutions")

    # 1. Stale whole-unit citation stays a raw string in Relation.rows().
    b.add_table("nodes", [{"id": 1, "cite": None}], key="id", types={"cite": laceleaf.Citation})
    old_ref = b["nodes"].rows()[0]["unit_ref"]
    b.add_table("nodes", [{"id": 1, "cite": b.cite(old_ref)}], key="id", mode="append")
    row_node = b["nodes"].rows()[0]
    assert row_node["cite"] == f"unit:{old_ref}"
    assert isinstance(row_node["cite"], str)

    # 2. Local keyed tables with unit_ref use ONLY declared cite_columns.
    b.add_table("awards", [{"id": 1, "evidence": c}], key="id", types={"evidence": laceleaf.Citation})
    b.add_table("plain", [{"id": 1, "cite": c.ref}], key="id")

    sql_awards = b.sql("SELECT unit_ref, id, evidence FROM awards").rows()
    assert isinstance(sql_awards[0]["evidence"], laceleaf.Citation)
    assert sql_awards[0]["evidence"].quote == "Euna Solutions"

    sql_plain = b.sql("SELECT unit_ref, id, cite FROM plain").rows()
    assert isinstance(sql_plain[0]["cite"], str)
    assert sql_plain[0]["cite"] == c.ref

    # 3. Queries without local keyed/derived unit_ref hydrate case-insensitive 'cite' and leave plain strings alone.
    sql_ci = b.sql("SELECT cite AS CITE FROM citations").rows()
    assert len(sql_ci) == 1 and isinstance(sql_ci[0]["CITE"], laceleaf.Citation)
    assert sql_ci[0]["CITE"].quote == "Euna Solutions"

    sql_non_cite = b.sql("SELECT 'not-a-cite' AS cite").rows()
    assert sql_non_cite == [{"cite": "not-a-cite"}]


def test_held_sql_relation_rows_keeps_pinned_citation_after_table_replaced(b: laceleaf.Bucket, tmp_path: Path) -> None:
    """A held SQL relation resolves citation declarations and refs against its pinned revision across table replacement."""
    src = tmp_path / "src.txt"
    src.write_text("Prefix Example quote suffix.", encoding="utf-8")
    b.add_files("files", [src])
    f_ref = b["files"].rows()[0]["unit_ref"]
    c = b.cite(f_ref, start=7, end=20)
    assert c.quote == "Example quote"
    b.add_table("awards", [{"id": 1, "evidence": c}], key="id", types={"evidence": laceleaf.Citation})

    held = b.sql("SELECT unit_ref, evidence FROM awards")
    first = held.rows()
    assert isinstance(first[0]["evidence"], laceleaf.Citation)
    assert first[0]["evidence"].quote == "Example quote"

    # Drop and recreate awards with a plain text evidence column
    b.drop("awards")
    b.add_table("awards", [{"id": 1, "evidence": "plain text note"}], key="id")

    fresh = b.sql("SELECT unit_ref, evidence FROM awards").rows()
    assert fresh[0]["evidence"] == "plain text note"

    # Calling rows() again on the held relation must still resolve its pinned Citation
    second = held.rows()
    assert isinstance(second[0]["evidence"], laceleaf.Citation)
    assert second[0]["evidence"].quote == "Example quote"
