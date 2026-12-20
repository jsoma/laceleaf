"""Tests for B5: batch set-based citation validation in Finalizer (eliminating N+1 SELECT 1 queries)."""
from __future__ import annotations

from typing import Any

import pytest
from read_spy import ReadLog, spy_reads

import laceleaf


def _install_spy(b: laceleaf.Bucket, monkeypatch: pytest.MonkeyPatch) -> ReadLog:
    return spy_reads(monkeypatch, b)


def _evidence_queries(spy: ReadLog, layer: str) -> list[str]:
    return spy.queries(f"{layer}_evidence")


def _evidence_rows_fetched(spy: ReadLog, layer: str) -> int:
    return spy.rows(f"{layer}_evidence")


def _seed_multi_cite_upstream(b: laceleaf.Bucket, count: int) -> tuple[dict[str, list[str]], dict[str, str]]:
    """Create `docs` with `count` rows and upstream layer `s1` where each row cites 2 spans (listed in `s1_evidence`).

    Returns `(cites_by_s1_ref, doc_ref_to_s1_ref)`.
    """
    b.add_table(
        "docs",
        [
            {
                "id": f"D-{i:03d}",
                "grp": f"G-{i // 5}",
                "body": f"Alpha-{i:03d} and Beta-{i:03d}",
            }
            for i in range(count)
        ],
        key="id",
    )

    @laceleaf.tool(columns={"doc_id": str, "grp": str})
    def extract_two(row: laceleaf.Row) -> dict[str, Any]:
        num = row["id"].split("-")[1]
        return {
            "doc_id": row["id"],
            "grp": row["grp"],
            "cite": [
                row.cite(f"Alpha-{num}", field="body", label="alpha"),
                row.cite(f"Beta-{num}", field="body", label="beta"),
            ],
        }

    s = b["docs"].run(extract_two, into="s1", strict=True).summary
    assert s.with_results == count
    # A multi-citation row stores the list in its `cite` column; `s1_evidence` has one row per citation.
    assert b.sql("SELECT count(*) FROM s1 WHERE len(cite) = 2").fetchone() == (count,)
    assert b.sql("SELECT count(*) FROM s1_evidence").fetchone() == (count * 2,)

    cites_by_s1_ref: dict[str, list[str]] = {}
    for res_ref, _label, cite in b.sql(
        "SELECT result_ref, label, cite FROM s1_evidence ORDER BY result_ref, label"
    ).fetchall():
        cites_by_s1_ref.setdefault(str(res_ref), []).append(str(cite))

    doc_to_s1: dict[str, str] = {
        str(src_ref): str(u_ref)
        for u_ref, src_ref in b.sql("SELECT unit_ref, input_unit_ref FROM s1").fetchall()
    }
    return cites_by_s1_ref, doc_to_s1


def test_swapped_citations_rejected_across_using_over_group_and_explicit_columns(b: laceleaf.Bucket) -> None:
    """Codex #4311/#4325 regression: Row A MUST NOT pass Row B's valid citation in any passthrough path."""
    b.add_table(
        "docs",
        [
            {"id": "A", "grp": "G1", "body": "Alpha-A and Beta-A"},
            {"id": "B", "grp": "G2", "body": "Alpha-B and Beta-B"},
        ],
        key="id",
    )

    @laceleaf.tool(columns={"doc_id": str})
    def single_upstream(row: laceleaf.Row) -> dict[str, Any]:
        return {"doc_id": row["id"], "cite": row.cite(f"Alpha-{row['id']}", field="body")}

    @laceleaf.tool(columns={"doc_id": str, "grp": str})
    def multi_upstream(row: laceleaf.Row) -> dict[str, Any]:
        return {
            "doc_id": row["id"],
            "grp": row["grp"],
            "cite": [
                row.cite(f"Alpha-{row['id']}", field="body", label="alpha"),
                row.cite(f"Beta-{row['id']}", field="body", label="beta"),
            ],
        }

    b["docs"].run(single_upstream, into="s_single", strict=True)
    b["docs"].run(multi_upstream, into="s_multi", strict=True)

    # 1. Swapped single-cite passthrough via using= in one batch -> both units fail with citation_mismatch.
    @laceleaf.tool(columns={"doc_id": str})
    def swap_using_single(batch: laceleaf.Batch) -> list[dict[str, Any]]:
        units = list(batch)
        assert len(units) == 2
        c0 = units[0].using["s_single"][0]["cite"]
        c1 = units[1].using["s_single"][0]["cite"]
        return [
            units[0].result(doc_id=units[0]["id"], cite=c1),
            units[1].result(doc_id=units[1]["id"], cite=c0),
        ]

    s1 = b["docs"].run(swap_using_single, into="out_swap_single", using=["s_single"], batch=2).summary
    assert (s1.with_results, s1.failed) == (0, 2)
    codes = [c for (c,) in b.sql("SELECT code FROM out_swap_single_status").fetchall()]
    assert codes == ["citation_mismatch", "citation_mismatch"]

    # 2. Swapped multi-cite evidence passthrough via using= in one batch -> both units fail.
    ev_map: dict[str, list[str]] = {}
    for res_ref, cite in b.sql("SELECT result_ref, cite FROM s_multi_evidence ORDER BY result_ref, label").fetchall():
        ev_map.setdefault(str(res_ref), []).append(str(cite))

    @laceleaf.tool(columns={"doc_id": str})
    def swap_using_multi(batch: laceleaf.Batch) -> list[dict[str, Any]]:
        units = list(batch)
        assert len(units) == 2
        r0 = units[0].using["s_multi"][0]["unit_ref"]
        r1 = units[1].using["s_multi"][0]["unit_ref"]
        return [
            units[0].result(doc_id=units[0]["id"], cite=ev_map[r1][0]),
            units[1].result(doc_id=units[1]["id"], cite=ev_map[r0][0]),
        ]

    s2 = b["docs"].run(swap_using_multi, into="out_swap_using_multi", using=["s_multi"], batch=2).summary
    assert (s2.with_results, s2.failed) == (0, 2)
    assert [c for (c,) in b.sql("SELECT code FROM out_swap_using_multi_status").fetchall()] == [
        "citation_mismatch",
        "citation_mismatch",
    ]

    # 3. Swapped multi-cite evidence passthrough via over="s_multi" in one batch -> both units fail.
    @laceleaf.tool(columns={"doc_id": str})
    def swap_over_multi(batch: laceleaf.Batch) -> list[dict[str, Any]]:
        units = list(batch)
        assert len(units) == 2
        return [
            units[0].result(doc_id=units[0]["doc_id"], cite=ev_map[units[1].ref][0]),
            units[1].result(doc_id=units[1]["doc_id"], cite=ev_map[units[0].ref][0]),
        ]

    s3 = b["s_multi"].run(swap_over_multi, into="out_swap_over_multi", batch=2).summary
    assert (s3.with_results, s3.failed) == (0, 2)
    assert [c for (c,) in b.sql("SELECT code FROM out_swap_over_multi_status").fetchall()] == [
        "citation_mismatch",
        "citation_mismatch",
    ]

    # 4. Explicit Citation-typed columns: Row A passing its own cite in primary_cite and Row B's in secondary_cite fails.
    s_refs_by_doc = dict(b.sql("SELECT doc_id, unit_ref FROM s_multi").fetchall())

    @laceleaf.tool(columns={"doc_id": str, "primary_cite": laceleaf.Citation, "secondary_cite": laceleaf.Citation})
    def steal_in_second_col(batch: laceleaf.Batch) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for u in batch:
            own = ev_map[u.ref]
            if u["doc_id"] == "A":
                other = ev_map[s_refs_by_doc["B"]]
                out.append(u.result(doc_id="A", primary_cite=own[0], secondary_cite=other[0]))
            else:
                out.append(u.result(doc_id="B", primary_cite=own[0], secondary_cite=own[1]))
        return out

    s4 = b["s_multi"].run(steal_in_second_col, into="out_swap_cols", batch=2).summary
    assert (s4.with_results, s4.failed) == (1, 1)
    assert b.sql("SELECT doc_id FROM out_swap_cols").fetchall() == [("B",)]
    assert b.sql("SELECT code FROM out_swap_cols_status WHERE last_attempt = 'failed'").fetchall() == [
        ("citation_mismatch",)
    ]

    # 5. Grouped layer over s_multi: Group G1 cannot pass Group G2's member citation.
    @laceleaf.tool(columns={"grp_name": str}, input="selection")
    def steal_across_groups(group: laceleaf.Selection) -> dict[str, Any]:
        if group.group_key == "G1":
            return {"grp_name": "G1", "cite": ev_map[s_refs_by_doc["B"]][0]}
        return {"grp_name": str(group.group_key), "cite": ev_map[group.rows[0].ref]}

    s5 = b["s_multi"].per("grp").run(steal_across_groups, into="out_swap_grp").summary
    assert (s5.with_results, s5.failed) == (1, 1)
    assert b.sql("SELECT grp_name FROM out_swap_grp").fetchall() == [("G2",)]
    assert b.sql("SELECT code FROM out_swap_grp_status WHERE last_attempt = 'failed'").fetchall() == [
        ("citation_mismatch",)
    ]


def test_batch_using_layer_evidence_eliminates_n_plus_1_queries(
    b: laceleaf.Bucket,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """50 rows passing through 100 citations from `using=['s1']` evidence run in O(1) DuckDB query, not N+1."""
    cites_by_s1_ref, _ = _seed_multi_cite_upstream(b, 50)

    @laceleaf.tool(columns={"doc_id": str})
    def forward_using(batch: laceleaf.Batch) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for unit in batch:
            upstream_ref = str(unit.using["s1"][0]["unit_ref"])
            out.append(unit.result(doc_id=unit["id"], cite=cites_by_s1_ref[upstream_ref]))
        return out

    spy = _install_spy(b, monkeypatch)
    summary = b["docs"].run(forward_using, into="s2_using", using=["s1"], batch=50, strict=True).summary
    ev_queries = _evidence_queries(spy, "s1")
    ev_rows = _evidence_rows_fetched(spy, "s1")
    assert (summary.with_results, summary.failed) == (50, 0)
    assert b.sql("SELECT count(*) FROM s2_using").fetchone() == (50,)
    assert b.sql("SELECT count(*) FROM s2_using_evidence").fetchone() == (100,)
    assert len(ev_queries) == 1, f"expected 1 batch evidence query, got {len(ev_queries)}: {ev_queries[:5]}"
    assert ev_rows == 100, f"expected 100 matched evidence rows transferred, got {ev_rows}"


def test_batch_over_layer_and_multiple_citation_columns_eliminate_n_plus_1_queries(
    b: laceleaf.Bucket,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """50 rows over upstream layer `s1` with 2 explicit Citation columns run in O(1) DuckDB query (saved + unsaved)."""
    cites_by_s1_ref, _ = _seed_multi_cite_upstream(b, 50)

    @laceleaf.tool(columns={"doc_id": str, "first_cite": laceleaf.Citation, "second_cite": laceleaf.Citation})
    def forward_over_cols(batch: laceleaf.Batch) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for unit in batch:
            c1, c2 = cites_by_s1_ref[unit.ref]
            out.append(unit.result(doc_id=unit["doc_id"], first_cite=c1, second_cite=c2))
        return out

    # Saved run
    spy_saved = _install_spy(b, monkeypatch)
    summary = b["s1"].run(forward_over_cols, into="s2_over", batch=50, strict=True).summary
    ev_queries_saved = _evidence_queries(spy_saved, "s1")
    ev_rows_saved = _evidence_rows_fetched(spy_saved, "s1")
    assert (summary.with_results, summary.failed) == (50, 0)
    assert b.sql("SELECT count(*) FROM s2_over").fetchone() == (50,)
    assert b.sql("SELECT count(*) FROM s2_over_evidence").fetchone() == (100,)
    assert len(ev_queries_saved) == 1, f"expected 1 batch evidence query, got {len(ev_queries_saved)}"
    assert ev_rows_saved == 100

    sample = b.sql("SELECT first_cite, second_cite FROM s2_over WHERE doc_id = 'D-000'").fetchone()
    assert sample is not None
    assert b.read(sample[0]).quote == "Alpha-000"
    assert b.read(sample[1]).quote == "Beta-000"

    # Unsaved run (reuse=False so all 50 units normalize fresh)
    spy_unsaved = _install_spy(b, monkeypatch)
    mem = b["s1"].run(forward_over_cols, batch=50, reuse=False, strict=True)
    assert len(mem) == 50
    assert mem.failures == []
    assert isinstance(mem[0]["first_cite"], laceleaf.Citation)
    assert isinstance(mem[0]["second_cite"], laceleaf.Citation)
    ev_queries_unsaved = _evidence_queries(spy_unsaved, "s1")
    ev_rows_unsaved = _evidence_rows_fetched(spy_unsaved, "s1")
    assert len(ev_queries_unsaved) == 1, f"expected 1 batch evidence query, got {len(ev_queries_unsaved)}"
    assert ev_rows_unsaved == 100


def test_batch_reference_layer_and_group_evidence_eliminate_n_plus_1_queries(
    b: laceleaf.Bucket,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reference-layer and Group member evidence passthrough run in O(1) DuckDB query across 50 rows / 10 groups."""
    cites_by_s1_ref, doc_to_s1 = _seed_multi_cite_upstream(b, 50)
    b.add_table("meta_ref", [{"k": "1", "v": "ok"}], key="k")

    @laceleaf.tool(columns={"doc_id": str})
    def forward_from_ref(batch: laceleaf.Batch) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for unit in batch:
            s1_ref = doc_to_s1[unit.ref]
            out.append(unit.result(doc_id=unit["id"], cite=cites_by_s1_ref[s1_ref]))
        return out

    spy_ref = _install_spy(b, monkeypatch)
    s_ref = b["docs"].run(
        forward_from_ref, into="s2_ref", reference=["s1", "meta_ref"], batch=50, strict=True
    ).summary
    ev_queries_ref = _evidence_queries(spy_ref, "s1")
    ev_rows_ref = _evidence_rows_fetched(spy_ref, "s1")
    assert (s_ref.with_results, s_ref.failed) == (50, 0)
    assert b.sql("SELECT count(*) FROM s2_ref_evidence").fetchone() == (100,)
    assert len(ev_queries_ref) == 1, f"expected 1 batch evidence query, got {len(ev_queries_ref)}"
    assert ev_rows_ref == 100

    # Grouped passthrough over s1 (10 groups * 5 members * 2 cites = 100 citations; 1 set query per group, not 300 N+1)
    @laceleaf.tool(columns={"grp_name": str, "n_cites": int}, input="selection")
    def collect_group_cites(group: laceleaf.Selection) -> dict[str, Any]:
        cites = [c for member in group.rows for c in cites_by_s1_ref[member.ref]]
        return {"grp_name": str(group.group_key), "n_cites": len(cites), "cite": cites}

    spy_grp = _install_spy(b, monkeypatch)
    s_grp = b["s1"].per("grp").run(collect_group_cites, into="s2_grp", strict=True).summary
    ev_queries_grp = _evidence_queries(spy_grp, "s1")
    ev_rows_grp = _evidence_rows_fetched(spy_grp, "s1")
    assert (s_grp.with_results, s_grp.failed) == (10, 0)
    assert b.sql("SELECT count(*) FROM s2_grp_evidence").fetchone() == (100,)
    assert len(ev_queries_grp) == 10, f"expected 1 query per group (10), got {len(ev_queries_grp)}"
    assert ev_rows_grp == 0   # each group's check is one set query that returns only citations it cannot find


def test_sparse_selection_bounds_rows_transferred_from_large_evidence_table(
    b: laceleaf.Bucket,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Codex #4520 regression: forwarding 1 citation over 1,000 upstream rows (2,000 evidence rows) transfers O(1) rows."""
    cites_by_s1_ref, doc_to_s1 = _seed_multi_cite_upstream(b, 1000)

    # 1. Sparse over="s1" via limit(1)
    @laceleaf.tool(columns={"doc_id": str})
    def forward_one_over(row: laceleaf.Row) -> dict[str, Any]:
        return {"doc_id": row["doc_id"], "cite": cites_by_s1_ref[row.ref][0]}

    spy_over = _install_spy(b, monkeypatch)
    s_over = b["s1"].limit(1).run(forward_one_over, into="sparse_over", strict=True).summary
    ev_q_over = _evidence_queries(spy_over, "s1")
    ev_rows_over = _evidence_rows_fetched(spy_over, "s1")
    assert (s_over.with_results, s_over.failed) == (1, 0)
    assert len(ev_q_over) == 1, f"expected 1 query, got {len(ev_q_over)}"
    assert ev_rows_over <= 2, f"expected O(1) rows transferred (<= 2), got {ev_rows_over}"

    # 2. Sparse using=["s1"] via limit(1)
    @laceleaf.tool(columns={"doc_id": str})
    def forward_one_using(row: laceleaf.Row) -> dict[str, Any]:
        s1_ref = str(row.using["s1"][0]["unit_ref"])
        return {"doc_id": row["id"], "cite": cites_by_s1_ref[s1_ref][0]}

    spy_using = _install_spy(b, monkeypatch)
    s_using = b["docs"].limit(1).run(forward_one_using, into="sparse_using", using=["s1"], strict=True).summary
    ev_q_using = _evidence_queries(spy_using, "s1")
    ev_rows_using = _evidence_rows_fetched(spy_using, "s1")
    assert (s_using.with_results, s_using.failed) == (1, 0)
    assert len(ev_q_using) == 1, f"expected 1 query, got {len(ev_q_using)}"
    assert ev_rows_using <= 2, f"expected O(1) rows transferred (<= 2), got {ev_rows_using}"

    # 3. Sparse reference=["s1"] via limit(1)
    @laceleaf.tool(columns={"doc_id": str})
    def forward_one_ref(row: laceleaf.Row) -> dict[str, Any]:
        s1_ref = doc_to_s1[row.ref]
        return {"doc_id": row["id"], "cite": cites_by_s1_ref[s1_ref][0]}

    spy_ref = _install_spy(b, monkeypatch)
    s_ref = b["docs"].limit(1).run(forward_one_ref, into="sparse_ref", reference=["s1"], strict=True).summary
    ev_q_ref = _evidence_queries(spy_ref, "s1")
    ev_rows_ref = _evidence_rows_fetched(spy_ref, "s1")
    assert (s_ref.with_results, s_ref.failed) == (1, 0)
    assert len(ev_q_ref) == 1, f"expected 1 query, got {len(ev_q_ref)}"
    assert ev_rows_ref <= 2, f"expected O(1) rows transferred (<= 2), got {ev_rows_ref}"


def test_span_citation_authorized_by_carried_whole_unit_ref_and_scoped_per_unit(b: laceleaf.Bucket) -> None:
    """Codex #9557: a span Citation object is authorized when upstream evidence carries its whole-unit `unit:` ref,
    while a sibling unit that does not carry that whole-unit ref is still rejected."""
    b.add_table("docs", [{"id": 1, "body": "Alpha Beta"}, {"id": 2, "body": "Gamma Delta"}], key="id")
    refs = dict(b.sql("SELECT id, unit_ref FROM docs").fetchall())
    span_1 = b["docs"].row(refs[1]).cite("Alpha", field="body")
    span_2 = b["docs"].row(refs[2]).cite("Gamma", field="body")

    @laceleaf.tool(columns={"doc_id": int})
    def store_whole(row):
        return {"doc_id": row["id"], "cite": f"unit:{row.ref}"}

    assert b.run(store_whole, over="docs", into="upstream", strict=True).summary.failed == 0

    @laceleaf.tool(columns={"doc_id": int})
    def refine_span(row):
        return {"doc_id": row["doc_id"], "cite": span_1 if row["doc_id"] == 1 else span_2}

    summary = b.run(refine_span, over="upstream", into="refined", strict=True).summary
    assert (summary.with_results, summary.failed) == (2, 0)
    assert sorted(c.quote for c in b["refined"].citations()) == ["Alpha", "Gamma"]

    @laceleaf.tool(columns={"doc_id": int})
    def steal_sibling_span(row):
        # Unit 1 tries to return unit 2's span and vice versa: per-input scoping must reject both.
        return {"doc_id": row["doc_id"], "cite": span_2 if row["doc_id"] == 1 else span_1}

    stolen = b.run(steal_sibling_span, over="upstream", into="stolen", strict=False)
    assert stolen.summary.failed == 2
    codes = [r[0] for r in b.sql("SELECT code FROM stolen_status").fetchall()]
    assert codes == ["citation_mismatch", "citation_mismatch"]



