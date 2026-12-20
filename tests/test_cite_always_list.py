"""A layer's default `cite` column is always a list of citation refs, whatever the tool returns first."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from conftest import found_fields
from pydantic import BaseModel

import laceleaf
import laceleaf_tools
from tests.conftest import make_pdf

# every shape comes first once and second once; the last pair repeats a shape
PAIRS = [("scalar", "two"), ("one", "empty"), ("two", "none"), ("empty", "scalar"), ("none", "one"), ("two", "two")]
EXPECTED_CITES = {"scalar": 1, "one": 1, "two": 2, "empty": 0, "none": 0}


def _cite_for(row: laceleaf.Row, shape: str) -> Any:
    if shape == "scalar":
        return row.cite("Alpha", field="body")
    if shape == "one":
        return [row.cite("Alpha", field="body")]
    if shape == "two":
        return [row.cite("Alpha", field="body"), row.cite("Beta", field="body")]
    return [] if shape == "empty" else None


def _shape_tool() -> Any:
    @laceleaf.tool(columns={"tag": str})
    def shaped(row: laceleaf.Row) -> dict[str, Any]:
        return {"tag": row["shape"], "cite": _cite_for(row, row["shape"])}

    return shaped


def _check_layer(b: laceleaf.Bucket, shapes: tuple[str, ...]) -> None:
    assert dict(zip(b["out"].columns, map(str, b["out"].types), strict=True))["cite"] == "VARCHAR[]"
    by_id = {r["id"]: r for r in b["out"].rows()}
    for i, shape in enumerate(shapes, start=1):
        cite = by_id[i]["cite"]
        if EXPECTED_CITES[shape] == 0:
            assert cite is None
        else:
            assert isinstance(cite, list) and len(cite) == EXPECTED_CITES[shape]
            assert all(isinstance(c, laceleaf.Citation) for c in cite)
    assert len(b["out"].citations()) == sum(EXPECTED_CITES[s] for s in shapes)


@pytest.mark.parametrize(("first", "second"), PAIRS)
def test_any_cite_shape_pair_saves_in_one_batch(tmp_path: Path, first: str, second: str) -> None:
    with laceleaf.open(tmp_path / "b.bucket", create=True) as b:
        b.add_table(
            "notes",
            [{"id": 1, "shape": first, "body": "Alpha Beta"}, {"id": 2, "shape": second, "body": "Alpha Beta"}],
            key="id",
        )
        b["notes"].run(_shape_tool(), into="out", strict=True)
        _check_layer(b, (first, second))


@pytest.mark.parametrize(("first", "second"), PAIRS)
def test_any_cite_shape_pair_saves_across_reopened_runs(tmp_path: Path, first: str, second: str) -> None:
    path = tmp_path / "b.bucket"
    with laceleaf.open(path, create=True) as b:
        b.add_table("notes", [{"id": 1, "shape": first, "body": "Alpha Beta"}], key="id")
        b["notes"].run(_shape_tool(), into="out", strict=True)
    with laceleaf.open(path) as b:
        b.add_table(
            "notes",
            [{"id": 1, "shape": first, "body": "Alpha Beta"}, {"id": 2, "shape": second, "body": "Alpha Beta"}],
            key="id",
        )
        b["notes"].run(_shape_tool(), into="out", strict=True)
        _check_layer(b, (first, second))


def test_declared_citation_column_holds_one_citation(b: laceleaf.Bucket) -> None:
    b.add_table("notes", [{"id": 1, "body": "Alpha Beta"}], key="id")

    @laceleaf.tool(columns={"src": laceleaf.Citation})
    def single(row: laceleaf.Row) -> dict[str, Any]:
        return {"src": row.cite("Alpha", field="body")}

    @laceleaf.tool(columns={"src": laceleaf.Citation})
    def listed(row: laceleaf.Row) -> dict[str, Any]:
        return {"src": [row.cite("Alpha", field="body")]}

    b["notes"].run(single, into="one", strict=True)
    assert dict(zip(b["one"].columns, map(str, b["one"].types), strict=True))["src"] == "VARCHAR"
    assert isinstance(b["one"].rows()[0]["src"], laceleaf.Citation)

    with pytest.raises(laceleaf.LaceleafError) as exc:
        b["notes"].run(listed, into="many", strict=True)
    assert exc.value.code == "citation_mismatch"


class Vendor(BaseModel):
    vendor: str | None = None


class Invoice(BaseModel):
    vendor: str | None = None
    amount: str | None = None


def _found(text: str) -> dict[str, Any]:
    """The vendor and the amount named in `text`, each quoted: 2, 1 or 0 citations."""
    return found_fields({name: {"value": word if word in text else None, "quote": word if word in text else None}
                         for name, word in (("vendor", "Acme"), ("amount", "500"))})


@pytest.fixture
def invoice_tool() -> Any:
    eng = "cite_always_list_invoices"
    laceleaf_tools.register_extractor(eng, lambda _sys, user: _found(user), version="1")
    yield laceleaf_tools.extract(schema=Invoice, source="body", engine=eng)
    laceleaf_tools.unregister_extractor(eng)


def _counts(rows: Any) -> dict[int, int | None]:
    return {r["id"]: None if r["cite"] is None else len(r["cite"]) for r in rows}


def test_extract_lists_two_one_and_no_cites_in_preview_saved_and_reopened(tmp_path: Path, invoice_tool: Any) -> None:
    path = tmp_path / "b.bucket"
    bodies = ["Acme paid 500", "Acme memo", "Blank sheet"]
    with laceleaf.open(path, create=True) as b:
        b.add_table("docs", [{"id": i, "body": t} for i, t in enumerate(bodies)], key="id")
        assert _counts(b["docs"].run(invoice_tool).rows) == {0: 2, 1: 1, 2: None}
        assert _counts(b["docs"].run(invoice_tool, into="inv", strict=True).rows()) == {0: 2, 1: 1, 2: None}
    with laceleaf.open(path) as b:
        b.add_table("docs", [{"id": 3, "body": "Acme notice"}], key="id")
        b["docs"].run(invoice_tool, into="inv", strict=True)
        assert _counts(b["inv"].rows()) == {0: 2, 1: 1, 2: None, 3: 1}


def test_extract_over_an_empty_table_keeps_cite_a_list_once_rows_arrive(b: laceleaf.Bucket, invoice_tool: Any) -> None:
    b.add_table("docs", [], key="id", types={"id": int, "body": str})
    b["docs"].run(invoice_tool, into="inv", strict=True)
    b.add_table("docs", [{"id": 1, "body": "Acme paid 500"}], key="id")
    b["docs"].run(invoice_tool, into="inv", strict=True)
    assert _counts(b["inv"].rows()) == {1: 2}


def test_extract_multi_rows_from_one_document_hold_two_one_and_no_cites(b: laceleaf.Bucket) -> None:
    b.add_table("docs", [{"id": 1, "body": "Acme paid 500"}], key="id")
    eng = "cite_always_list_multi"
    items = [_found("Acme 500"), _found("Acme"), _found("")]
    laceleaf_tools.register_extractor(eng, lambda _sys, _user: {"items": items}, version="1")
    try:
        b["docs"].run(laceleaf_tools.extract(schema=Invoice, source="body", engine=eng, multi=True), into="out", strict=True)
    finally:
        laceleaf_tools.unregister_extractor(eng)
    assert sorted(len(r["cite"] or []) for r in b["out"].rows()) == [0, 1, 2]


def test_cite_helpers_take_a_cite_list(b: laceleaf.Bucket, tmp_path: Path) -> None:
    pdf = make_pdf(tmp_path / "two.pdf", ["Acme Corp", "Beta LLC"])
    b.add_files("docs", [pdf])
    eng = "test_cite_helpers_take_a_cite_list"

    def respond(_sys: str, _user: str) -> dict[str, Any]:
        return found_fields({"vendor": {"value": "Beta LLC", "quote": "Beta LLC", "page": 2}})

    laceleaf_tools.register_extractor(eng, respond, version="1")
    try:
        b["docs"].run(laceleaf_tools.extract(schema=Vendor, engine=eng), into="vendors", strict=True)
    finally:
        laceleaf_tools.unregister_extractor(eng)
    assert b.sql("SELECT len(cite), cite_page(cite), page_of(cite) FROM vendors").fetchone() == (1, 2, 2)
    assert b.sql("SELECT file_ref(cite) = file_ref(cite[1]) FROM vendors").fetchone() == (True,)
    assert b.sql("SELECT cite_page(NULL::VARCHAR[]), cite_page([]::VARCHAR[])").fetchone() == (None, None)


def test_cite_helpers_refuse_a_list_of_two(b: laceleaf.Bucket, tmp_path: Path) -> None:
    pdf = make_pdf(tmp_path / "two.pdf", ["Acme Corp", "Beta LLC"])
    b.add_files("docs", [pdf])

    @laceleaf.tool(columns={"tag": str})
    def two_pages(file: laceleaf.File) -> dict[str, Any]:
        return {"tag": "both", "cite": [file.page(1).cite("Acme Corp"), file.page(2).cite("Beta LLC")]}

    b["docs"].run(two_pages, into="tags", strict=True)
    with pytest.raises(Exception, match=r"use UNNEST\(cite\) for all of them or cite_page\(cite\[1\]\) for the first"):
        b.sql("SELECT cite_page(cite) FROM tags").fetchall()
    assert b.sql("SELECT cite_page(cite[1]) FROM tags").fetchone() == (1,)
    assert b.sql("SELECT cite_page(c) FROM (SELECT unnest(cite) AS c FROM tags) ORDER BY 1").fetchall() == [(1,), (2,)]


def test_passed_on_cite_lists_flatten_and_read_takes_one(b: laceleaf.Bucket) -> None:
    b.add_table("notes", [{"id": 1, "body": "Alpha Beta"}], key="id")

    @laceleaf.tool(columns={"tag": str})
    def first(row: laceleaf.Row) -> dict[str, Any]:
        return {"tag": "a", "cite": row.cite("Alpha", field="body")}

    @laceleaf.tool(columns={"tag": str})
    def combine(row: laceleaf.Row) -> dict[str, Any]:
        upstream = row.reference_rows("firsts")[0]
        return {"tag": "b", "cite": [upstream["cite"], row.cite("Beta", field="body")]}

    b["notes"].run(first, into="firsts", strict=True)
    b["notes"].run(combine, into="combined", reference="firsts", strict=True)
    (row,) = b["combined"].rows()
    assert [c.quote for c in row["cite"]] == ["Alpha", "Beta"]

    (one,) = b.sql("SELECT cite FROM firsts").fetchone()
    assert b.read(one).quote == "Alpha"
    (two,) = b.sql("SELECT cite FROM combined").fetchone()
    with pytest.raises(laceleaf.LaceleafError) as exc:
        b.read(two)
    assert exc.value.code == "invalid_argument"


def test_multi_relation_search_returns_cite_lists(b: laceleaf.Bucket) -> None:
    b.add_table("notes", [{"id": 1, "body": "harbor pumps contract"}], key="id")
    b.add_table("memos", [{"id": 1, "text": "harbor budget memo"}], key="id")

    @laceleaf.tool(columns={"text": str})
    def copy(row: laceleaf.Row) -> dict[str, Any]:
        return {"text": row["body"], "cite": row.cite("harbor", field="body")}

    b["notes"].run(copy, into="note_text", strict=True)
    hits = b.search(["note_text", "memos"], "harbor").fetchall()
    by_rel = {h[0]: h[7] for h in hits}  # found_in, unit_ref, file, page, t0, t1, text, cite, score
    assert by_rel["note_text"] == ["notes:1.0#body:0-6"]
    assert by_rel["memos"] is None
