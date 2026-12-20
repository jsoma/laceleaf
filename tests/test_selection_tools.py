"""Selection tools: a tool says it takes a selection; a run says how to divide the work (group_by= or per())."""
from __future__ import annotations

from typing import Any

import pytest

import laceleaf
from laceleaf.errors import LaceleafError

INVOICES = [
    {"id": 1, "vendor": "Acme", "total": 100.0, "paid": False},
    {"id": 2, "vendor": "Acme", "total": 50.0, "paid": True},
    {"id": 3, "vendor": "Beta", "total": 20.0, "paid": False},
    {"id": 4, "vendor": "Cobb", "total": 5.0, "paid": False},
]


@pytest.fixture
def invoices(b: laceleaf.Bucket) -> laceleaf.Bucket:
    b.add_table("invoices", INVOICES, key="id")
    return b


def _summarizer(calls: list[Any], fail: set[Any] | None = None) -> Any:
    @laceleaf.tool(name="summarize", columns={"n": int, "summary": str}, input="selection")
    def summarize(sel: laceleaf.Selection) -> dict[str, Any]:
        calls.append(sel.group_key)
        if fail and sel.group_key in fail:
            raise RuntimeError("model timed out")
        rows = list(sel.rows)
        return {
            "n": len(sel),
            "summary": ", ".join(f"{r['id']}:{r['total']}" for r in rows),
            "cite": [r.cite(str(r["vendor"]), field="vendor") for r in rows],
        }

    return summarize


def test_the_three_run_forms(invoices: laceleaf.Bucket) -> None:
    b = invoices
    per_invoice: list[Any] = []

    @laceleaf.tool(columns={"doubled": float})
    def read_total(invoice: laceleaf.Row) -> dict[str, Any]:
        per_invoice.append(invoice["id"])
        return {"doubled": invoice["total"] * 2}

    b["invoices"].run(read_total, into="totals")
    assert sorted(per_invoice) == [1, 2, 3, 4]

    calls: list[Any] = []
    summarize = _summarizer(calls)
    s = b["invoices"].run(summarize, into="summary").summary
    assert (s.processed, calls) == (1, [None])
    assert b.sql("SELECT n FROM summary").fetchall() == [(4,)]

    calls.clear()
    b["invoices"].run(summarize, into="by_vendor", group_by="vendor")
    assert sorted(calls) == ["Acme", "Beta", "Cobb"]
    assert b.sql("SELECT vendor, n FROM by_vendor ORDER BY vendor").fetchall() == [("Acme", 2), ("Beta", 1), ("Cobb", 1)]
    for (cite,) in b.sql("SELECT cite FROM by_vendor_evidence").fetchall():
        assert b.read(cite).quote in {"Acme", "Beta", "Cobb"}

    # the same layer with no change reuses every call
    calls.clear()
    assert b["invoices"].run(summarize, into="by_vendor", group_by="vendor").summary.reused == 3
    assert calls == []


def test_per_handle_after_a_filter(invoices: laceleaf.Bucket) -> None:
    b = invoices
    calls: list[Any] = []
    summarize = _summarizer(calls)
    vendors = b["invoices"].filter("paid = false").per("vendor")
    p = vendors.plan(summarize, into="unpaid")
    assert (p.to_run, p.reused) == (3, 0)
    vendors.run(summarize, into="unpaid")
    assert b.sql("SELECT vendor, n FROM unpaid ORDER BY vendor").fetchall() == [("Acme", 1), ("Beta", 1), ("Cobb", 1)]
    # membership is evaluated when the handle is used: an invoice paid since makes Acme's group empty
    b.add_table("invoices", [{"id": 1, "vendor": "Acme", "total": 100.0, "paid": True}], key="id")
    calls.clear()
    assert vendors.plan(summarize, into="unpaid").to_run == 0
    assert vendors.run(summarize, into="unpaid").summary.reused == 2
    assert calls == []
    with pytest.raises(LaceleafError) as e:
        b["invoices"].per("nope")
    assert e.value.code == "invalid_argument"


def test_invoice_13_reruns_only_acme_and_a_failed_rerun_keeps_its_summary(invoices: laceleaf.Bucket) -> None:
    b = invoices
    calls: list[Any] = []
    b["invoices"].run(_summarizer(calls), into="by_vendor", group_by="vendor")
    before = dict(b.sql("SELECT vendor, summary FROM by_vendor").fetchall())

    @laceleaf.tool(columns={"loud": str})
    def shout(row: laceleaf.Row) -> dict[str, Any]:
        return {"loud": str(row["summary"]).upper()}

    b["by_vendor"].run(shout, into="loud")

    b.add_table("invoices", [{"id": 13, "vendor": "Acme", "total": 7.0, "paid": False}], key="id")
    calls.clear()
    p = b["invoices"].plan(_summarizer(calls), into="by_vendor", group_by="vendor")
    assert (p.to_run, p.reused, p.rerun) == (1, 2, {"group membership changed": 1})

    # a failed rerun keeps Acme's previous summary, and says the attempt failed
    s = b["invoices"].run(_summarizer(calls, fail={"Acme"}), into="by_vendor", group_by="vendor").summary
    assert (s.failed, s.reused, calls) == (1, 2, ["Acme"])
    assert dict(b.sql("SELECT vendor, summary FROM by_vendor").fetchall()) == before
    assert b.sql("SELECT state, last_attempt FROM by_vendor_status ORDER BY last_attempt").fetchall() == [
        ("done", "done"), ("done", "done"), ("out_of_date", "failed")]

    # the next run replaces Acme's summary only
    calls.clear()
    s = b["invoices"].run(_summarizer(calls), into="by_vendor", group_by="vendor").summary
    assert (s.processed, s.reused, calls) == (1, 2, ["Acme"])
    after = dict(b.sql("SELECT vendor, summary FROM by_vendor").fetchall())
    assert after["Acme"] == "1:100.0, 2:50.0, 13:7.0"
    assert {k: v for k, v in after.items() if k != "Acme"} == {k: v for k, v in before.items() if k != "Acme"}
    assert b.sql("SELECT count(*) FROM by_vendor").fetchone() == (3,)

    # a layer using by_vendor reruns only Acme's row
    p = b["by_vendor"].plan(shout, into="loud")
    assert (p.to_run, p.reused) == (1, 2)


def test_an_empty_selection_is_one_call_ungrouped_and_none_grouped(invoices: laceleaf.Bucket) -> None:
    b = invoices
    calls: list[Any] = []

    @laceleaf.tool(columns={"n": int}, input="selection")
    def count(sel: laceleaf.Selection) -> dict[str, Any]:
        calls.append(sel.group_key)
        return {"n": len(sel)}

    none = b["invoices"].filter("total > 1000")
    assert none.plan(count).to_run == 1
    assert [r["n"] for r in none.run(count)] == [0]
    none.run(count, into="count_none")
    assert b.sql("SELECT n FROM count_none").fetchall() == [(0,)]
    calls.clear()
    assert none.plan(count, group_by="vendor").to_run == 0
    none.run(count, into="count_by", group_by="vendor")
    assert calls == [] and b.sql("SELECT count(*) FROM count_by").fetchone() == (0,)

    # a whole named table that empties is counted again as zero
    b.run(count, over="invoices", into="count_all")
    b.add_table("invoices", [], key="id", mode="replace")
    b.run(count, over="invoices", into="count_all")
    assert b.sql("SELECT n FROM count_all").fetchall() == [(0,)]


def test_duckdb_group_by_agg_works_on_laceleaf_relations(invoices: laceleaf.Bucket) -> None:
    rel = invoices["invoices"].group_by("vendor").agg("sum(total) AS t").order("vendor")
    assert rel.fetchall() == [("Acme", 150.0), ("Beta", 20.0), ("Cobb", 5.0)]
    assert not hasattr(laceleaf, "GroupedRelation") and not hasattr(laceleaf, "Group")


def test_refusals(invoices: laceleaf.Bucket) -> None:
    b = invoices

    @laceleaf.tool(columns={"v": int})
    def per_row(row: laceleaf.Row) -> dict[str, Any]:
        return {"v": 1}

    with pytest.raises(LaceleafError) as e:
        b["invoices"].run(per_row, into="x", group_by="vendor")
    assert e.value.code == "invalid_argument"
    with pytest.raises(LaceleafError) as e:
        b["invoices"].run(_summarizer([]), into="y", batch=2)
    assert e.value.code == "invalid_argument"
    with pytest.raises(TypeError):
        b["invoices"].run(per_row, into="z", together=True)  # type: ignore[call-arg]
    with pytest.raises(LaceleafError):
        laceleaf.tool(columns={"v": int}, input="rows")(lambda u: {"v": 1})
    # a layer keeps how it divides the work
    b["invoices"].run(_summarizer([]), into="by_vendor", group_by="vendor")
    with pytest.raises(LaceleafError) as e:
        b["invoices"].run(_summarizer([]), into="by_vendor")
    assert e.value.code == "invalid_argument"


def _joiner(calls: list[str]) -> Any:
    @laceleaf.tool(name="seq", columns={"ids": str}, input="selection")
    def seq(sel: laceleaf.Selection) -> dict[str, Any]:
        out = ",".join(str(r["id"]) for r in sel)
        calls.append(out)
        return {"ids": out}

    return seq


@pytest.fixture
def rowsrc(b: laceleaf.Bucket) -> laceleaf.Bucket:
    b.add_table("rowsrc", [{"id": 1}, {"id": 2}, {"id": 3}], key="id")
    return b


def test_a_reordered_selection_is_a_new_version(rowsrc: laceleaf.Bucket) -> None:
    b, calls = rowsrc, []
    b.sql("SELECT * FROM rowsrc ORDER BY id ASC").run(_joiner(calls), into="seq")
    p = b.sql("SELECT * FROM rowsrc ORDER BY id DESC").plan(_joiner(calls), into="seq")
    assert (p.to_run, p.reused, p.rerun) == (1, 0, {"group membership changed": 1})
    s = b.sql("SELECT * FROM rowsrc ORDER BY id DESC").run(_joiner(calls), into="seq").summary
    assert (s.processed, s.reused) == (1, 0)
    assert b.sql("SELECT ids FROM seq").fetchall() == [("3,2,1",)]
    assert calls == ["1,2,3", "3,2,1"]


def test_an_identical_ordered_rerun_reuses(rowsrc: laceleaf.Bucket) -> None:
    b, calls = rowsrc, []
    b.sql("SELECT * FROM rowsrc ORDER BY id DESC").run(_joiner(calls), into="seq")
    s = b.sql("SELECT * FROM rowsrc ORDER BY id DESC").run(_joiner(calls), into="seq").summary
    assert (s.processed, s.reused, calls) == (0, 1, ["3,2,1"])


def test_an_unordered_rerun_reuses(rowsrc: laceleaf.Bucket) -> None:
    b, calls = rowsrc, []
    for over in ("SELECT * FROM rowsrc WHERE id > 0", "rowsrc"):
        b.run(_joiner(calls), over=over, into=f"seq_{len(calls)}")
        s = b.run(_joiner(calls), over=over, into=f"seq_{len(calls) - 1}").summary
        assert (s.processed, s.reused) == (0, 1)
    assert len(calls) == 2


def test_a_reordered_preview_is_not_promoted(rowsrc: laceleaf.Bucket) -> None:
    b, calls = rowsrc, []
    assert [r["ids"] for r in b.sql("SELECT * FROM rowsrc ORDER BY id DESC").run(_joiner(calls))] == ["3,2,1"]
    s = b.sql("SELECT * FROM rowsrc ORDER BY id ASC").run(_joiner(calls), into="seq").summary
    assert (s.processed, s.reused_from_preview) == (1, 0)
    assert b.sql("SELECT ids FROM seq").fetchall() == [("1,2,3",)]
    # the same order as the preview is promoted
    s = b.sql("SELECT * FROM rowsrc ORDER BY id DESC").run(_joiner(calls), into="seq_desc").summary
    assert (s.processed, s.reused_from_preview) == (0, 1)
    assert calls == ["3,2,1", "1,2,3"]


@pytest.fixture
def docs12(b: laceleaf.Bucket) -> laceleaf.Bucket:
    b.add_table("docs", [{"id": i, "team": "t"} for i in range(1, 13)], key="id")
    return b


def _warm_matches_cold(b: laceleaf.Bucket, first: Any, second: Any, name: str, **kw: Any) -> None:
    calls: list[str] = []
    first().run(_joiner(calls), into=f"{name}_warm", **kw)
    second().run(_joiner(calls), into=f"{name}_warm", **kw)
    second().run(_joiner(calls), into=f"{name}_cold", **kw)
    warm = b.sql(f"SELECT ids FROM {name}_warm").fetchall()
    assert warm == b.sql(f"SELECT ids FROM {name}_cold").fetchall() == [(calls[-1],)]


def test_a_chained_or_nested_order_is_what_the_version_hashes(docs12: laceleaf.Bucket) -> None:
    b = docs12

    def chained(way: str) -> Any:
        return lambda: b["docs"].order(f"id {way}").limit(12).project("unit_ref, id, team")

    _warm_matches_cold(b, chained("ASC"), chained("DESC"), "chained", group_by="team")
    nested_desc = lambda: b.sql("SELECT * FROM (SELECT * FROM docs ORDER BY id DESC LIMIT 12) t")  # noqa: E731
    _warm_matches_cold(b, lambda: b.sql("SELECT * FROM docs"), nested_desc, "nested")
    assert b.sql("SELECT ids FROM nested_cold").fetchone() == (",".join(str(i) for i in range(12, 0, -1)),)


def test_a_named_source_and_an_order_by_unit_ref_are_different_versions(docs12: laceleaf.Bucket) -> None:
    b = docs12
    _warm_matches_cold(b, lambda: b["docs"], lambda: b.sql("SELECT * FROM docs ORDER BY unit_ref"), "lexical")
    assert b.sql("SELECT ids FROM lexical_cold").fetchone() == ("1,10,11,12,2,3,4,5,6,7,8,9",)


def test_identical_reruns_reuse_with_no_calls(docs12: laceleaf.Bucket) -> None:
    b = docs12
    calls: list[str] = []
    for n, over in enumerate((lambda: b["docs"], lambda: b["docs"].filter("id > 2"),
                              lambda: b.sql("SELECT * FROM docs ORDER BY id DESC"))):
        over().run(_joiner(calls), into=f"same_{n}")
        before = len(calls)
        s = over().run(_joiner(calls), into=f"same_{n}").summary
        assert (s.processed, s.reused, len(calls)) == (0, 1, before), n
        s = over().run(_joiner(calls), into=f"same_by_{n}", group_by="team").summary
        s = over().run(_joiner(calls), into=f"same_by_{n}", group_by="team").summary
        assert (s.processed, s.reused) == (0, 1), n
