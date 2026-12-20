"""Tools that read and cite `reference=` rows, and which units rerun when those rows or the view over them change."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from conftest import make_pdf

import laceleaf
from laceleaf.errors import LaceleafError


def test_cite_rows_from_referenced_table_and_liveness(tmp_path: Path) -> None:
    b = laceleaf.open(tmp_path / "b", create=True)
    b.add_table(
        "payments",
        [
            {"payment_id": "P-1", "vendor": "Acme Paving", "amount": 5000},
            {"payment_id": "P-2", "vendor": "Unknown Co", "amount": 1200},
        ],
        key="payment_id",
    )
    b.add_table(
        "contracts",
        [
            {"contract_id": "C-1", "vendor": "Acme Paving", "title": "Bridge Deck Repair"},
        ],
        key="contract_id",
    )

    @laceleaf.tool(
        columns={
            "contract_id": str,
            "payment_cite": laceleaf.Citation,
            "contract_cite": laceleaf.Citation,
        }
    )
    def link(row: laceleaf.Row) -> dict[str, Any]:
        for c in row.reference_rows("contracts"):
            if c["vendor"] == row["vendor"]:
                # Also verify direct lookup via reference_row(name, unit_ref)
                looked = row.reference_row("contracts", c.ref)
                assert looked["contract_id"] == "C-1"
                return {
                    "contract_id": looked["contract_id"],
                    "payment_cite": row.cite(field="vendor"),
                    "contract_cite": looked.cite(field="title"),
                }
        return {
            "contract_id": None,
            "payment_cite": row.cite(field="vendor"),
            "contract_cite": None,
        }

    # Unsaved run works and returns resolved Citation objects for both sides.
    mem = b["payments"].run(link, reference="contracts")
    assert len(mem) == 2
    p1_mem = next(r for r in mem if r["payment_id"] == "P-1")
    assert isinstance(p1_mem["contract_cite"], laceleaf.Citation)
    assert p1_mem["contract_cite"].quote == "Bridge Deck Repair"
    assert p1_mem["contract_cite"].found_in == "contracts"

    # Saved run persists both citations and bucket.read() resolves the contract citation live.
    rel = b["payments"].run(link, into="links", reference="contracts", strict=True)
    assert rel.summary.failed == 0
    rows = {r["payment_id"]: r for r in b["links"].to_arrow_table().to_pylist()}
    c_cite_ref = rows["P-1"]["contract_cite"]
    assert isinstance(c_cite_ref, str) and c_cite_ref.startswith("contracts:")
    resolved = b.read(c_cite_ref)
    assert resolved.quote == "Bridge Deck Repair"
    assert resolved.found_in == "contracts"

    # Editing the referenced contract bumps its unit_ref and makes the old contract citation gone.
    b.add_table(
        "contracts",
        [{"contract_id": "C-1", "vendor": "Acme Paving", "title": "Bridge Deck Resurfacing"}],
        key="contract_id",
        mode="append",
    )
    with pytest.raises(LaceleafError) as exc_gone:
        b.read(c_cite_ref)
    assert exc_gone.value.code == "gone"

    # Re-running updates the citation to the new contract version and makes it readable again.
    rel2 = b["payments"].run(link, into="links", reference="contracts", strict=True)
    assert rel2.summary.processed == 2
    new_cite_ref = b.sql("SELECT contract_cite FROM links WHERE payment_id = 'P-1'").fetchone()[0]
    assert new_cite_ref != c_cite_ref
    assert b.read(new_cite_ref).quote == "Bridge Deck Resurfacing"
    b.close()


def test_whole_set_can_cite_reference_rows_and_pass_reference_layer_cites(tmp_path: Path) -> None:
    b = laceleaf.open(tmp_path / "b", create=True)
    b.add_table("payments", [{"id": "P-1", "vendor": "Acme"}], key="id")
    b.add_table("contracts", [{"id": "C-1", "vendor": "Acme", "title": "Road Work"}], key="id")

    @laceleaf.tool(columns={"vendor_cite": laceleaf.Citation})
    def tag_contract(row: laceleaf.Row) -> dict[str, Any]:
        return {"vendor_cite": row.cite(field="vendor")}

    b["contracts"].run(tag_contract, into="contract_tags", strict=True)

    @laceleaf.tool(
        input="selection",
        columns={
            "payment_id": str,
            "contract_title_cite": laceleaf.Citation,
            "passed_tag_cite": laceleaf.Citation,
        },
    )
    def match_all(sel: laceleaf.Selection) -> list[dict[str, Any]]:
        c_rows = sel.reference_rows("contracts")
        tag_rows = sel.reference["contract_tags"].to_arrow_table().to_pylist()
        out = []
        for p in sel:
            out.append({
                "input_unit_ref": p.ref,
                "payment_id": p["id"],
                "contract_title_cite": c_rows[0].cite(field="title"),
                "passed_tag_cite": tag_rows[0]["vendor_cite"],
            })
        return out

    rel = b["payments"].run(match_all, into="whole_links", reference=["contracts", "contract_tags"], strict=True)
    assert rel.summary.failed == 0
    row = b["whole_links"].to_arrow_table().to_pylist()[0]
    assert b.read(row["contract_title_cite"]).quote == "Road Work"
    assert b.read(row["passed_tag_cite"]).quote == "Acme"
    b.close()


def test_keyed_reference_invalidation_zero_to_one_edit_and_delete(tmp_path: Path) -> None:
    b = laceleaf.open(tmp_path / "b", create=True)
    b.add_table(
        "payments",
        [
            {"payment_id": "P-1", "dept": "Parks", "amount": 100},
            {"payment_id": "P-2", "dept": "Works", "amount": 200},
        ],
        key="payment_id",
    )
    # Initially ONLY Works has a contract; Parks has zero contracts.
    b.add_table(
        "contracts",
        [{"contract_id": "C-W1", "agency": "Works", "title": "Paving"}],
        key="contract_id",
    )

    seen_calls: list[str] = []

    @laceleaf.tool(columns={"matched": str, "contract_cite": laceleaf.Citation})
    def match_by_agency(row: laceleaf.Row) -> dict[str, Any]:
        seen_calls.append(row["payment_id"])
        # Keyed reference scopes unit.reference["contracts"] and reference_rows("contracts") to matching key only.
        matches = row.reference_rows("contracts")
        rel_ids = [r[0] for r in row.reference["contracts"].project("contract_id").fetchall()]
        assert rel_ids == [m["contract_id"] for m in matches]
        if not matches:
            return {"matched": "none", "contract_cite": None}
        return {
            "matched": ",".join(sorted(m["contract_id"] for m in matches)),
            "contract_cite": matches[0].cite(field="title"),
        }

    ref_spec = {"contracts": ("dept", "agency")}
    rel1 = b["payments"].run(match_by_agency, into="links", reference=ref_spec, strict=True)
    assert (rel1.summary.processed, rel1.summary.reused) == (2, 0)
    assert sorted(seen_calls) == ["P-1", "P-2"]
    assert dict(b.sql("SELECT payment_id, matched FROM links").fetchall()) == {"P-1": "none", "P-2": "C-W1"}

    # Downstream layer using `links` should only wait/rerun for affected units too.
    downstream_calls: list[str] = []

    @laceleaf.tool(columns={"label": str})
    def summarize(row: laceleaf.Row) -> dict[str, Any]:
        downstream_calls.append(row["payment_id"])
        return {"label": f"{row['payment_id']}->{row.using['links'][0]['matched']}"}

    b["payments"].run(summarize, into="summaries", using="links", strict=True)
    assert sorted(downstream_calls) == ["P-1", "P-2"]

    # (a) 0 -> 1: adding a Parks contract MUST refresh P-1 and MUST NOT rerun P-2.
    seen_calls.clear()
    downstream_calls.clear()
    b.add_table(
        "contracts",
        [{"contract_id": "C-P1", "agency": "Parks", "title": "Trees"}],
        key="contract_id",
        mode="append",
    )
    p = b["payments"].plan(match_by_agency, into="links", reference=ref_spec)
    assert (p.to_run, p.reused, p.rerun) == (1, 1, {"reference changed": 1})

    rel2 = b["payments"].run(match_by_agency, into="links", reference=ref_spec, strict=True)
    assert (rel2.summary.processed, rel2.summary.reused) == (1, 1)
    assert seen_calls == ["P-1"]
    assert dict(b.sql("SELECT payment_id, matched FROM links").fetchall()) == {"P-1": "C-P1", "P-2": "C-W1"}

    rel_down2 = b["payments"].run(summarize, into="summaries", using="links", strict=True)
    assert (rel_down2.summary.processed, rel_down2.summary.reused) == (1, 1)
    assert downstream_calls == ["P-1"]

    # (b) Editing C-W1 refreshes ONLY P-2, NOT P-1.
    seen_calls.clear()
    b.add_table(
        "contracts",
        [{"contract_id": "C-W1", "agency": "Works", "title": "Paving Phase 2"}],
        key="contract_id",
        mode="append",
    )
    rel3 = b["payments"].run(match_by_agency, into="links", reference=ref_spec, strict=True)
    assert (rel3.summary.processed, rel3.summary.reused) == (1, 1)
    assert seen_calls == ["P-2"]

    # (c) Deleting C-P1 refreshes ONLY P-1, NOT P-2.
    seen_calls.clear()
    b.delete_rows("contracts", "C-P1")
    rel4 = b["payments"].run(match_by_agency, into="links", reference=ref_spec, strict=True)
    assert (rel4.summary.processed, rel4.summary.reused) == (1, 1)
    assert seen_calls == ["P-1"]
    assert dict(b.sql("SELECT payment_id, matched FROM links").fetchall()) == {"P-1": "none", "P-2": "C-W1"}
    b.close()


def test_keyed_reference_against_saved_view_refreshes_only_matching_key(tmp_path: Path) -> None:
    b = laceleaf.open(tmp_path / "b", create=True)
    b.add_table(
        "payments",
        [
            {"id": "P-1", "dept": "Parks"},
            {"id": "P-2", "dept": "Works"},
        ],
        key="id",
    )
    b.add_table(
        "contracts",
        [
            {"id": "C-1", "dept": "Parks", "amount": 100, "active": True},
            {"id": "C-2", "dept": "Works", "amount": 200, "active": True},
        ],
        key="id",
    )
    b.save_view("active", "SELECT * FROM contracts WHERE active")

    calls: list[str] = []

    @laceleaf.tool(columns={"total": int})
    def sum_active(row: laceleaf.Row) -> dict[str, Any]:
        calls.append(row["id"])
        amt = sum(int(r["amount"]) for r in row.reference_rows("active"))
        return {"total": amt}

    rel1 = b["payments"].run(sum_active, into="totals", reference={"active": "dept"}, strict=True)
    assert (rel1.summary.processed, rel1.summary.reused) == (2, 0)
    assert dict(b.sql("SELECT id, total FROM totals").fetchall()) == {"P-1": 100, "P-2": 200}

    # Changing a projected value on Parks refreshes ONLY P-1, not P-2.
    calls.clear()
    b.add_table(
        "contracts",
        [{"id": "C-1", "dept": "Parks", "amount": 150, "active": True}],
        key="id",
        mode="append",
    )
    p = b["payments"].plan(sum_active, into="totals", reference={"active": "dept"})
    assert (p.to_run, p.reused) == (1, 1)
    rel2 = b["payments"].run(sum_active, into="totals", reference={"active": "dept"}, strict=True)
    assert (rel2.summary.processed, rel2.summary.reused) == (1, 1)
    assert calls == ["P-1"]
    assert dict(b.sql("SELECT id, total FROM totals").fetchall()) == {"P-1": 150, "P-2": 200}
    b.close()


@pytest.mark.parametrize("use_view", [False, True], ids=["layer", "saved_view"])
def test_keyed_reference_reopen(tmp_path: Path, use_view: bool) -> None:
    path = tmp_path / "bucket"
    ref = "live_labels" if use_view else "labels"

    @laceleaf.tool(columns={"label": str})
    def label(row: laceleaf.Row) -> dict[str, str]:
        return {"label": row["vendor"]}

    @laceleaf.tool(columns={"matched": int})
    def match(row: laceleaf.Row) -> dict[str, int]:
        return {"matched": len(list(row.reference_rows(ref)))}

    with laceleaf.open(path, create=True) as b:
        b.add_table("contracts", [{"id": "C1", "vendor": "Acme"}], key="id")
        b.add_table("payments", [{"id": "P1", "vendor": "Acme"}, {"id": "P2", "vendor": "Other"}], key="id")
        b["contracts"].run(label, into="labels", strict=True)
        if use_view:
            b.save_view(ref, "SELECT * FROM labels")
        b["payments"].run(match, into="matches", reference={ref: ("vendor", "label")}, strict=True)

    with laceleaf.open(path) as b:
        assert b.sql("SELECT id, matched FROM matches ORDER BY id").fetchall() == [("P1", 1), ("P2", 0)]
        assert b["payments"].plan(match, into="matches", reference={ref: ("vendor", "label")}).reused == 2
        b.add_table("contracts", [{"id": "C2", "vendor": "Other"}], key="id", mode="append")
        b["contracts"].run(label, into="labels", strict=True)
        result = b["payments"].run(match, into="matches", reference={ref: ("vendor", "label")}, strict=True)
        assert (result.summary.processed, result.summary.reused) == (1, 1)
        assert b.sql("SELECT id, matched FROM matches ORDER BY id").fetchall() == [("P1", 1), ("P2", 1)]


def test_a_keyed_reference_refuses_a_row_outside_the_units_match(tmp_path: Path) -> None:
    b = laceleaf.open(tmp_path / "b", create=True)
    b.add_table("payments", [{"id": "P-1", "dept": "Parks"}], key="id")
    b.add_table(
        "contracts",
        [
            {"id": "C-1", "agency": "Parks", "title": "Trees"},
            {"id": "C-2", "agency": "Works", "title": "Paving"},
        ],
        key="id",
    )
    works_ref = b.sql("SELECT unit_ref FROM contracts WHERE id = 'C-2'").fetchone()[0]

    @laceleaf.tool(columns={"c": laceleaf.Citation})
    def peek_other_agency(row: laceleaf.Row) -> dict[str, Any]:
        other = row.reference_row("contracts", works_ref)
        return {"c": other.cite(field="title")}

    with pytest.raises(LaceleafError) as exc_scope:
        b["payments"].run(peek_other_agency, into="scoped", reference={"contracts": ("dept", "agency")}, strict=True)
    assert exc_scope.value.code == "unknown_ref"

    b.close()


def test_saved_view_in_reference_tracks_sql_and_upstream_changes(b, tmp_path):
    pdf = make_pdf(tmp_path / "case.pdf", ["Page one alpha", "Page two beta"])
    b.add_files("filings", [pdf])

    @laceleaf.tool(columns={"text": str})
    def read_page(page, *, tag="v1"):
        return {"text": f"{tag}:{page.text()}"}

    b.run(read_page(tag="v1"), over=b.pages("filings"), into="page_rows")
    b.save_view("active_text", "SELECT file, page, text FROM page_rows WHERE page = 1")

    @laceleaf.tool(columns={"summary": str})
    def summarize(file):
        rows = file.reference["active_text"].fetchall()
        return {"summary": "|".join(r[2] for r in rows)}

    assert b.run(summarize, over="filings", reference=["active_text"], into="summaries").summary.with_results == 1
    assert "v1:Page one alpha" in b.sql("SELECT summary FROM summaries").fetchone()[0]

    # Unchanged rerun is reused
    assert b.plan(summarize, over="filings", reference=["active_text"], into="summaries").reused == 1

    # Changing view SQL (page 1 -> page 2) with unchanged upstream marks summaries out_of_date
    b.save_view("active_text", "SELECT file, page, text FROM page_rows WHERE page = 2")
    assert b.sql("SELECT state FROM summaries_status").fetchone()[0] == "out_of_date"
    assert b.plan(summarize, over="filings", reference=["active_text"], into="summaries").to_run == 1
    b.run(summarize, over="filings", reference=["active_text"], into="summaries")
    assert "v1:Page two beta" in b.sql("SELECT summary FROM summaries").fetchone()[0]
    assert b.plan(summarize, over="filings", reference=["active_text"], into="summaries").reused == 1

    # Rerunning upstream layer under active_text marks summaries out_of_date too
    b.run(read_page(tag="v2"), over=b.pages("filings"), into="page_rows")
    assert b.sql("SELECT state FROM summaries_status").fetchone()[0] == "out_of_date"
    assert b.plan(summarize, over="filings", reference=["active_text"], into="summaries").to_run == 1
