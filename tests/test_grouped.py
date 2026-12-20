"""Selection tools called once per group (`rel.per(...)`, `group_by=`) or once for the whole selection."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

import laceleaf
from laceleaf.errors import LaceleafError


def _sample_dispatches() -> list[dict[str, Any]]:
    return [
        {"record_id": "R-1", "publisher": "Ledger", "beat": "transit", "headline": "Depot roof leak"},
        {"record_id": "R-2", "publisher": "Ledger", "beat": "transit", "headline": "Emergency masonry bid"},
        {"record_id": "R-3", "publisher": "Health Desk", "beat": "health", "headline": "Ambulance targets"},
        {"record_id": "R-4", "publisher": "Health Desk", "beat": "health", "headline": "Clinic staffing memo"},
        {"record_id": "R-5", "publisher": None, "beat": "budget", "headline": "Unsigned bridge memo"},
        {"record_id": "R-6", "publisher": "null", "beat": "budget", "headline": "Literal null publisher"},
    ]


def test_group_by_partial_reuse_and_direct_source_citations(tmp_path: Path) -> None:
    calls: list[Any] = []

    @laceleaf.tool(columns={"row_count": int, "summary": str}, input="selection")
    def summarize(group: laceleaf.Selection, *, tag: str = "v1") -> dict[str, Any]:
        calls.append(group.group_key)
        headlines = [str(r["headline"]) for r in group]
        return {
            "row_count": len(group),
            "summary": f"{tag}:{group.group_key!r} -> {' | '.join(headlines)}",
            "cite": [r.cite(str(r["headline"]), field="headline") for r in group],
        }

    bucket_dir = tmp_path / "b"
    rows = _sample_dispatches()
    with laceleaf.open(bucket_dir, create=True) as b:
        b.add_table("dispatches", rows, key="record_id", mode="replace")

        # Plan reports grouped grain cleanly.
        p0 = b["dispatches"].per("publisher").plan(summarize(tag="v1"), into="summaries")
        assert p0.to_run == 4
        assert p0.reused == 0
        assert "4 groups from 6 dispatches (by publisher)" in p0.grain

        # Cold run: 4 distinct groups (Ledger, Health Desk, None, "null" — None != "null").
        rel = b["dispatches"].per("publisher").run(summarize(tag="v1"), into="summaries")
        assert rel.summary.failed == 0
        assert rel.summary.processed == 4
        assert len(calls) == 4

        out = {
            r[0]: (r[1], r[2])
            for r in b.sql("SELECT publisher, row_count, summary FROM summaries").fetchall()
        }
        assert len(out) == 4
        assert None in out and "null" in out
        assert out["Ledger"][0] == 2
        assert out["Health Desk"][0] == 2
        assert out[None][0] == 1
        assert out["null"][0] == 1

        # All 6 live citations point directly at `dispatches`, not an intermediate packet table.
        ev = b.sql("SELECT result_ref, cite FROM summaries_evidence").fetchall()
        assert len(ev) == 6
        cited_relations = {b.read(cite_ref).unit_ref.partition(":")[0] for _, cite_ref in ev}
        assert cited_relations == {"dispatches"}
        for _, cite_ref in ev:
            snip = b.read(cite_ref)
            assert snip.quote and snip.quote in snip.text

    # Reopen bucket: unchanged run executes 0 tool calls.
    calls.clear()
    with laceleaf.open(bucket_dir) as b:
        p1 = b["dispatches"].per("publisher").plan(summarize(tag="v1"), into="summaries")
        assert p1.to_run == 0 and p1.reused == 4
        rel1 = b["dispatches"].per("publisher").run(summarize(tag="v1"), into="summaries")
        assert rel1.summary.processed == 0 and rel1.summary.reused == 4
        assert calls == []

        # Edit 1 row in Health Desk -> ONLY Health Desk re-runs (1 call, 3 reused)!
        edited = [dict(r) for r in rows]
        edited[2]["headline"] = "Ambulance targets revised"
        b.add_table("dispatches", edited, key="record_id", mode="replace")

        p2 = b["dispatches"].per("publisher").plan(summarize(tag="v1"), into="summaries")
        assert p2.to_run == 1 and p2.reused == 3

        rel2 = b["dispatches"].per("publisher").run(summarize(tag="v1"), into="summaries")
        assert rel2.summary.failed == 0
        assert rel2.summary.processed == 1 and rel2.summary.reused == 3
        assert calls == ["Health Desk"]

        # Updated summary + all 6 citations live and pointing at current dispatches rows!
        hd = b.sql("SELECT summary FROM summaries WHERE publisher = 'Health Desk'").fetchone()
        assert hd is not None and "Ambulance targets revised" in hd[0]
        ev2 = b.sql("SELECT cite FROM summaries_evidence").fetchall()
        assert len(ev2) == 6
        assert any("Ambulance targets revised" in (b.read(c[0]).quote or "") for c in ev2)


def test_group_by_move_between_groups_and_empty_refresh(tmp_path: Path) -> None:
    calls: list[Any] = []

    @laceleaf.tool(columns={"row_count": int, "summary": str}, input="selection")
    def summarize(group: laceleaf.Selection) -> dict[str, Any]:
        calls.append(group.group_key)
        return {
            "row_count": len(group),
            "summary": f"{group.group_key!r}:{len(group)}",
            "cite": [r.cite(str(r["headline"]), field="headline") for r in group],
        }

    rows = _sample_dispatches()
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("dispatches", rows, key="record_id", mode="replace")
        rel0 = b["dispatches"].per("publisher").run(summarize, into="summaries")
        assert rel0.summary.failed == 0 and len(calls) == 4

        # Move 1 row from Ledger -> Health Desk: ONLY those 2 groups re-run (2 reused)!
        calls.clear()
        moved = [dict(r) for r in rows]
        moved[1]["publisher"] = "Health Desk"
        b.add_table("dispatches", moved, key="record_id", mode="replace")
        p_move = b["dispatches"].per("publisher").plan(summarize, into="summaries")
        assert p_move.to_run == 2 and p_move.reused == 2
        rel_move = b["dispatches"].per("publisher").run(summarize, into="summaries")
        assert rel_move.summary.failed == 0
        assert rel_move.summary.processed == 2 and rel_move.summary.reused == 2
        assert sorted(calls) == ["Health Desk", "Ledger"]
        counts_after_move = {
            r[0]: r[1] for r in b.sql("SELECT publisher, row_count FROM summaries").fetchall()
        }
        assert counts_after_move == {"Ledger": 1, "Health Desk": 3, None: 1, "null": 1}

        # Remove the final member of one group ("null"): group vanishes with 0 LLM calls, other 3 stay cached!
        calls.clear()
        without_null_str = [r for r in moved if r["publisher"] != "null"]
        b.add_table("dispatches", without_null_str, key="record_id", mode="replace")
        p_rm = b["dispatches"].per("publisher").plan(summarize, into="summaries")
        assert p_rm.to_run == 0 and p_rm.reused == 3
        rel_rm = b["dispatches"].per("publisher").run(summarize, into="summaries")
        assert rel_rm.summary.processed == 0 and rel_rm.summary.reused == 3 and calls == []
        assert b.sql("SELECT count(*) FROM summaries").fetchone() == (3,)
        assert b.sql("SELECT count(*) FROM summaries_evidence").fetchone() == (5,)

        # Emptying source table immediately hides all groups and re-running executes 0 calls.
        calls.clear()
        b.add_table("dispatches", [], key="record_id", mode="replace")
        assert b.sql("SELECT count(*) FROM summaries").fetchone() == (0,)
        rel_empty = b["dispatches"].per("publisher").run(summarize, into="summaries")
        assert rel_empty.summary.processed == 0 and calls == []


def test_group_by_multi_column_filtered_unsaved_and_using(tmp_path: Path) -> None:
    embed_calls: list[str] = []
    agg_calls: list[tuple[Any, ...]] = []

    @laceleaf.tool(columns={"norm": str})
    def normalize_headline(row: laceleaf.Row) -> dict[str, Any]:
        return {"norm": str(row["headline"]).upper(), "cite": row.cite(str(row["headline"]), field="headline")}

    @laceleaf.tool(columns={"joined": str}, input="selection")
    def combine_group(group: laceleaf.Selection) -> dict[str, Any]:
        agg_calls.append((group.group_key, len(group)))
        norms = [str(item["norm"]) for item in group.using["normed"]]
        cites = [item["cite"] for item in group.using["normed"]]
        return {"joined": " + ".join(sorted(norms)), "cite": cites}

    @laceleaf.tool(columns={"vec_tag": str}, input="selection")
    def dedup_agency(group: laceleaf.Selection) -> dict[str, Any]:
        embed_calls.append(str(group.group_key))
        return {
            "vec_tag": f"emb:{group.group_key}",
            "cite": [r.cite(str(r["agency"]), field="agency") for r in group],
        }

    with laceleaf.open(tmp_path / "b", create=True) as b:
        rows = _sample_dispatches()
        b.add_table("dispatches", rows, key="record_id", mode="replace")
        b["dispatches"].run(normalize_headline, into="normed")

        # Multi-column group_by with using= + passed-through citations + filtered selection.
        filtered = b["dispatches"].filter("publisher IS NOT NULL")
        res_mem = filtered.per("publisher", "beat").run(combine_group, using=["normed"])
        assert res_mem.processed == 3 and res_mem.reused == 0
        assert len(res_mem) == 3

        # SessionCache reuses unsaved grouped results!
        res_mem2 = filtered.per("publisher", "beat").run(combine_group, using=["normed"])
        assert res_mem2.processed == 0 and res_mem2.reused == 3

        # Save filtered grouped layer with using= and parallel=2.
        agg_calls.clear()
        saved = filtered.per("publisher", "beat").run(
            combine_group,
            into="by_pub_beat",
            using=["normed"],
            parallel=2,
        )
        assert saved.summary.failed == 0
        assert saved.summary.reused == 3  # promoted from SessionCache!
        assert agg_calls == []
        assert b.sql("SELECT count(*) FROM by_pub_beat_evidence").fetchone() == (5,)

        # Open-set content-keyed dedup via group_by("agency"): 4 rows with 2 unique strings -> 2 calls.
        b.add_table(
            "payments",
            [
                {"pid": "P1", "agency": "Public Works"},
                {"pid": "P2", "agency": "Public Works"},
                {"pid": "P3", "agency": "Public Works"},
                {"pid": "P4", "agency": "Water Authority"},
            ],
            key="pid",
            mode="replace",
        )
        dedup = b["payments"].per("agency").run(dedup_agency, into="agency_emb")
        assert dedup.summary.failed == 0
        assert sorted(embed_calls) == ["Public Works", "Water Authority"]
        assert b.sql("SELECT count(*) FROM agency_emb_evidence").fetchone() == (4,)

        # Refusals: bad column, a per-unit tool with group_by, changing group_by on existing layer.
        with pytest.raises(LaceleafError) as exc_col:
            b["payments"].per("missing")
        assert exc_col.value.code == "invalid_argument"

        with pytest.raises(LaceleafError) as exc_tog:
            b.run(normalize_headline, over="payments", into="bad_tog", group_by=("agency",))
        assert exc_tog.value.code == "invalid_argument"

        with pytest.raises(LaceleafError) as exc_chg:
            b["payments"].per("pid").run(dedup_agency, into="agency_emb")
        assert exc_chg.value.code == "invalid_argument"


def test_grouped_keyed_reference_status_reflects_staleness_before_rerun(tmp_path: Path) -> None:
    b = laceleaf.open(tmp_path / "b", create=True)
    b.add_table(
        "items",
        [
            {"id": "I-1", "dept": "Parks"},
            {"id": "I-2", "dept": "Works"},
        ],
        key="id",
    )
    b.add_table(
        "contracts",
        [
            {"id": "C-1", "dept": "Parks", "amount": 10},
            {"id": "C-2", "dept": "Works", "amount": 50},
        ],
        key="id",
    )

    @laceleaf.tool(columns={"contract_sum": int}, input="selection")
    def dept_totals(group: laceleaf.Selection) -> dict[str, Any]:
        total = sum(int(r["amount"]) for r in group.reference_rows("contracts"))
        return {"contract_sum": total}

    b["items"].per("dept").run(dept_totals, into="totals", reference={"contracts": "dept"}, strict=True)
    assert dict(b.sql("SELECT dept, contract_sum FROM totals").fetchall()) == {"Parks": 10, "Works": 50}

    # Update Parks contract amount 10 -> 20: status MUST reflect staleness for Parks BEFORE rerunning.
    b.add_table("contracts", [{"id": "C-1", "dept": "Parks", "amount": 20}], key="id", mode="append")
    p = b["items"].per("dept").plan(dept_totals, into="totals", reference={"contracts": "dept"})
    assert (p.to_run, p.reused) == (1, 1)

    status_rows = b.sql("SELECT unit_ref, state FROM totals_status ORDER BY unit_ref").fetchall()
    states = [st for _, st in status_rows]
    assert states.count("out_of_date") == 1
    assert states.count("done") == 1

    # Rerunning updates only Parks and clears stale status.
    rel2 = b["items"].per("dept").run(dept_totals, into="totals", reference={"contracts": "dept"}, strict=True)
    assert (rel2.summary.processed, rel2.summary.reused) == (1, 1)
    assert dict(b.sql("SELECT dept, contract_sum FROM totals").fetchall()) == {"Parks": 20, "Works": 50}
    assert all(st == "done" for _, st in b.sql("SELECT unit_ref, state FROM totals_status").fetchall())
    b.close()


def test_a_group_key_named_file_in_any_case_keeps_its_values(tmp_path: Path) -> None:
    @laceleaf.tool(columns={"n": int}, input="selection")
    def count(sel: laceleaf.Selection) -> dict[str, Any]:
        return {"n": len(sel)}

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("t", [{"id": 1, "FILE": "A"}, {"id": 2, "FILE": "B"}], key="id")
        b.run(count, over="t", group_by="FILE", into="out")
        assert sorted(v for (v,) in b.sql('SELECT "FILE" FROM out_status').fetchall()) == ["A", "B"]


def test_a_whole_selection_result_goes_stale_with_a_member_and_survives_a_failed_rerun(b: laceleaf.Bucket) -> None:
    b.add_table("vendors", [{"id": 1, "name": "Acme Co"}, {"id": 2, "name": "ACME"}, {"id": 3, "name": "Beta"}], key="id")

    @laceleaf.tool(name="cluster", columns={"members": list[str], "first": laceleaf.Citation}, input="selection")
    def cluster(selection: laceleaf.Selection) -> list[dict[str, Any]]:
        rows = sorted(selection, key=lambda r: r["id"])
        # a selection can be iterated again, and read as SQL
        assert len(selection) == len(list(selection)) == selection.relation.aggregate("count(*)").fetchall()[0][0]
        return [{"key": "all", "members": [r["name"] for r in rows], "first": rows[0].cite(field="name")}]

    @laceleaf.tool(name="cluster", columns={"members": list[str], "first": laceleaf.Citation}, input="selection")
    def broken(selection: laceleaf.Selection) -> None:
        raise RuntimeError("transient")

    def members() -> list[str]:
        return b.sql("SELECT members FROM clusters").fetchone()[0]

    two = "SELECT unit_ref FROM vendors WHERE id <= 2"
    assert b.run(cluster, over=two, into="clusters").summary.with_results == 1
    assert members() == ["Acme Co", "ACME"]
    assert b.read(b.sql("SELECT first FROM clusters").fetchone()[0]).quote == "Acme Co"
    assert b.run(cluster, over=two, into="clusters").summary.reused == 1
    assert b.plan(cluster, over="vendors", into="clusters").rerun == {"group membership changed": 1}

    b.add_table("vendors", [{"id": 2, "name": "ACME Inc"}], key="id")
    assert b.sql("SELECT state FROM clusters_status").fetchall() == [("out_of_date",)]
    assert b.run(cluster, over=two, into="clusters").summary.processed == 1
    assert members() == ["Acme Co", "ACME Inc"]

    assert b.plan(broken, over="vendors", into="clusters").rerun == {"tool changed": 1}
    assert b.run(broken, over="vendors", into="clusters").summary.failed == 1
    assert members() == ["Acme Co", "ACME Inc"]
    assert b.sql("SELECT state, last_attempt FROM clusters_status").fetchall() == [("out_of_date", "failed")]
    assert b.run(cluster, over="vendors", into="clusters").summary.processed == 1
    assert members() == ["Acme Co", "ACME Inc", "Beta"]


def test_selection_tool_reference_args_and_staleness(b):
    """A relation passed as a `reference_args` setting becomes a reference of the call, and its changes rerun it."""
    payments = b.add_table(
        "payments",
        [
            {"id": 1, "agency": "Water Dept"},
            {"id": 2, "agency": "water dept"},
            {"id": 3, "agency": "Riverton Water"},
        ],
        key="id",
    )

    calls = 0

    @laceleaf.tool(columns={"raw": str, "canonical": str}, input="selection", reference_args=("fixes",))
    def normalize(sel, *, field: str, fixes=None):
        nonlocal calls
        calls += 1
        fix_map: dict[str, str] = {}
        if fixes is not None:
            for raw, canon in sel.reference[fixes].project("raw, canonical").fetchall():
                fix_map[str(raw)] = str(canon)
        seen: dict[str, laceleaf.Row] = {}
        for row in sel:
            seen.setdefault(str(row[field]), row)
        return [
            row.result(raw=val, canonical=fix_map.get(val, val.title()), key=val)
            for val, row in sorted(seen.items())
        ]

    # A selection tool runs with one call over the whole selection.
    s1 = payments.run(normalize(field="agency"), into="agency_lookup").summary
    assert s1.layer == "agency_lookup" and s1.with_results == 1 and calls == 1

    # Identical run/plan reuses cleanly (0 calls).
    assert payments.plan(normalize(field="agency"), into="agency_lookup").reused == 1
    assert calls == 1

    # Adding fixes table and passing fixes=fixes_rel changes the recipe, so the call reruns.
    fixes = b.add_table("agency_fixes", [{"raw": "Riverton Water", "canonical": "Water Dept"}], key="raw")
    s2 = payments.run(normalize(field="agency", fixes=fixes), into="agency_lookup").summary
    assert s2.with_results == 1 and calls == 2
    assert (
        b.sql("SELECT canonical FROM agency_lookup WHERE raw = 'Riverton Water'").fetchone()
        == ("Water Dept",)
    )

    # Re-running with unchanged fixes reuses (0 calls).
    assert payments.run(normalize(field="agency", fixes=fixes), into="agency_lookup").summary.reused == 1 and calls == 2

    # Updating fixes table invalidates run_sig via reference_args=('fixes',) and recomputes automatically.
    b.add_table(
        "agency_fixes",
        [{"raw": "Riverton Water", "canonical": "Riverton Water"}],
        key="raw",
        mode="replace",
    )
    s3 = payments.run(normalize(field="agency", fixes=fixes), into="agency_lookup").summary
    assert s3.with_results == 1 and calls == 3
    assert (
        b.sql("SELECT canonical FROM agency_lookup WHERE raw = 'Riverton Water'").fetchone()
        == ("Riverton Water",)
    )


def test_using_a_grouped_or_whole_selection_layer_is_refused_and_points_at_reference(b: laceleaf.Bucket) -> None:
    b.add_table("t1", [{"id": i, "x": i} for i in range(3)], key="id")
    calls: list[Any] = []

    @laceleaf.tool(columns={"total": int}, input="selection")
    def whole(sel: laceleaf.Selection) -> list[dict[str, Any]]:
        calls.append(sel.group_key)
        return [{"total": len(sel)}]

    @laceleaf.tool(columns={"v": int})
    def per(row: laceleaf.Row) -> dict[str, Any]:
        return {"v": row["x"]}

    b["t1"].per("x").run(whole, into="by_x")
    with pytest.raises(LaceleafError, match=r"reference='by_x'") as e:
        b["t1"].run(per, using="by_x", into="out")
    assert e.value.code == "invalid_argument"
    b["t1"].run(whole, into="agg")
    calls.clear()
    with pytest.raises(LaceleafError, match=r"reference='agg'") as e:
        b["t1"].run(whole, using="agg", into="out2", strict=True)
    assert e.value.code == "invalid_argument" and calls == []
    # a per-unit upstream still works
    b["t1"].run(per, into="pl")
    assert b["t1"].run(whole, using="pl", into="out3").summary.processed == 1
