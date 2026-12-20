"""Tests for per-run caching of `unit.reference_row()`, `unit.reference_rows()`, and `unit.evidence()`."""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import pyarrow as pa
import pytest

import laceleaf
import laceleaf.relation as relation_mod
from laceleaf.errors import LaceleafError


def _track_relation_calls(monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    """Count DuckDB Relation materializations, materialized rows, and filters executed during a run."""
    counts = {"to_arrow_table": 0, "rows_materialized": 0, "filter": 0, "fetchall": 0}
    lock = threading.Lock()
    orig_wrap = relation_mod._wrap_relation_method
    orig_filter = relation_mod.Relation.filter
    orig_fetchall = relation_mod.Relation.fetchall

    def counting_wrap(rel: Any, name: str, method: Any) -> Any:
        wrapped = orig_wrap(rel, name, method)
        if name not in counts:
            return wrapped

        def counted(*args: Any, **kwargs: Any) -> Any:
            result = wrapped(*args, **kwargs)
            with lock:
                counts[name] += 1
                if name == "to_arrow_table":
                    counts["rows_materialized"] += result.num_rows
            return result

        return counted

    def counting_filter(self: Any, *args: Any, **kwargs: Any) -> Any:
        with lock:
            counts["filter"] += 1
        return orig_filter(self, *args, **kwargs)

    # Relation defines fetchall itself, so it never passes through _wrap_relation_method.
    def counting_fetchall(self: Any) -> Any:
        with lock:
            counts["fetchall"] += 1
        return orig_fetchall(self)

    monkeypatch.setattr(relation_mod, "_wrap_relation_method", counting_wrap)
    monkeypatch.setattr(relation_mod.Relation, "filter", counting_filter)
    monkeypatch.setattr(relation_mod.Relation, "fetchall", counting_fetchall)
    return counts


def test_unkeyed_reference_row_200_lookups_materializes_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    b = laceleaf.open(tmp_path / "b", create=True)
    b.add_table("payments", [{"id": f"P-{i:02d}", "idx": i} for i in range(50)], key="id")
    b.add_table(
        "contracts",
        [{"id": f"C-{i:03d}", "title": f"Contract Title {i:03d}"} for i in range(100)],
        key="id",
    )
    refs_by_id = {
        str(cid): str(uref)
        for cid, uref in b.sql("SELECT id, unit_ref FROM contracts ORDER BY id").fetchall()
    }
    ordered_refs = [refs_by_id[f"C-{i:03d}"] for i in range(100)]

    @laceleaf.tool(columns={"titles": str, "contract_cite": laceleaf.Citation})
    def lookup_four(row: laceleaf.Row) -> dict[str, Any]:
        base = (int(row["idx"]) * 2) % len(ordered_refs)
        picked = [row.reference_row("contracts", ordered_refs[(base + k) % len(ordered_refs)]) for k in range(4)]
        return {
            "titles": ",".join(str(r["id"]) for r in picked),
            "contract_cite": picked[0].cite(field="title"),
        }

    counts = _track_relation_calls(monkeypatch)
    rel = b["payments"].run(lookup_four, into="matched", reference="contracts", strict=True)
    assert rel.summary.processed == 50
    assert rel.summary.failed == 0
    assert counts["to_arrow_table"] == 1
    assert counts["filter"] == 0

    rows = {r["id"]: r for r in b["matched"].to_arrow_table().to_pylist()}
    assert len(rows) == 50
    for i in range(50):
        base = (i * 2) % 100
        expected_ids = ",".join(f"C-{(base + k) % 100:03d}" for k in range(4))
        assert rows[f"P-{i:02d}"]["titles"] == expected_ids
        resolved = b.read(rows[f"P-{i:02d}"]["contract_cite"])
        assert resolved.quote == f"Contract Title {base:03d}"
    b.close()


def test_keyed_reference_rows_and_row_materializes_per_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    b = laceleaf.open(tmp_path / "b", create=True)
    b.add_table(
        "payments",
        [
            {"id": f"P-{i:02d}", "dept": None if i == 49 else (f"D-{i % 4}" if i < 48 else "D-EMPTY")}
            for i in range(50)
        ],
        key="id",
    )
    b.add_table(
        "contracts",
        [
            {"id": f"C-{d}-{j}", "agency": f"D-{d}", "title": f"Agency {d} Item {j}"}
            for d in range(4)
            for j in range(5)
        ]
        + [{"id": "C-NULL", "agency": None, "title": "Orphan Contract"}],
        key="id",
    )

    @laceleaf.tool(columns={"count": int, "first_id": str, "contract_cite": laceleaf.Citation})
    def match_keyed(row: laceleaf.Row) -> dict[str, Any]:
        scoped = row.reference_rows("contracts")
        if not scoped:
            return {"count": 0, "first_id": "", "contract_cite": None}
        looked = [row.reference_row("contracts", r.ref) for r in scoped]
        assert [r["id"] for r in looked] == [r["id"] for r in scoped]
        return {
            "count": len(looked),
            "first_id": str(looked[0]["id"]),
            "contract_cite": looked[0].cite(field="title"),
        }

    counts = _track_relation_calls(monkeypatch)
    rel = b["payments"].run(
        match_keyed,
        into="keyed_out",
        reference={"contracts": ("dept", "agency")},
        strict=True,
    )
    assert rel.summary.processed == 50
    assert rel.summary.failed == 0
    # Keyed references reuse window-joined `sides` with zero extra DuckDB Relation queries.
    assert counts["to_arrow_table"] == 0
    assert counts["filter"] == 0
    assert counts["rows_materialized"] == 0

    rows = {r["id"]: r for r in b["keyed_out"].to_arrow_table().to_pylist()}
    assert rows["P-48"]["count"] == 0
    assert rows["P-49"]["count"] == 0
    for i in range(48):
        d = i % 4
        assert rows[f"P-{i:02d}"]["count"] == 5
        assert rows[f"P-{i:02d}"]["first_id"] == f"C-{d}-0"
        assert b.read(rows[f"P-{i:02d}"]["contract_cite"]).quote == f"Agency {d} Item 0"
    b.close()


def test_parallel_reference_row_citations_isolated_and_materialized_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    b = laceleaf.open(tmp_path / "b", create=True)
    b.add_table(
        "payments",
        [{"id": f"P-{i:02d}", "dept": f"D-{i % 4}", "target_idx": i} for i in range(40)],
        key="id",
    )
    b.add_table(
        "contracts",
        pa.table(
            {
                "id": [f"C-{i:02d}" for i in range(40)],
                "agency": [f"D-{i % 4}" for i in range(40)],
                "title": [f"Unique Title {i:02d}" for i in range(40)],
                "tags": [[f"tag-{i:02d}"] for i in range(40)],
            }
        ),
        key="id",
    )
    refs_by_idx = {
        int(str(cid).split("-")[1]): str(uref)
        for cid, uref in b.sql("SELECT id, unit_ref FROM contracts").fetchall()
    }
    seen_row_ids: set[int] = set()
    id_lock = threading.Lock()

    @laceleaf.tool(columns={"contract_id": str, "tag": str, "contract_cite": laceleaf.Citation})
    def cite_parallel(row: laceleaf.Row) -> dict[str, Any]:
        idx = int(row["target_idx"])
        target_ref = refs_by_idx[idx]
        c_row = row.reference_row("contracts", target_ref)
        c_row_again = row.reference_row("contracts", target_ref)
        # Fresh Row instances per lookup ensure zero shared mutable Row state across units or threads.
        assert c_row is not c_row_again
        c_row._using.append([{"poison": idx}])
        assert c_row_again._using == []
        # Mutating a nested list cell on one Row must not leak into subsequent lookups.
        tag_val = c_row["tags"][0]
        c_row["tags"].append(f"mutated-{idx}")
        assert c_row_again["tags"] == [f"tag-{idx:02d}"]
        with id_lock:
            seen_row_ids.add(id(c_row))
        return {
            "contract_id": str(c_row["id"]),
            "tag": str(tag_val),
            "contract_cite": c_row.cite(field="title"),
        }

    counts = _track_relation_calls(monkeypatch)
    rel = b["payments"].run(
        cite_parallel,
        into="par_unkeyed",
        reference="contracts",
        parallel=4,
        strict=True,
    )
    assert rel.summary.processed == 40
    assert rel.summary.failed == 0
    assert counts["to_arrow_table"] == 1
    assert counts["filter"] == 0

    out_rows = {r["id"]: r for r in b["par_unkeyed"].to_arrow_table().to_pylist()}
    for i in range(40):
        rec = out_rows[f"P-{i:02d}"]
        assert rec["contract_id"] == f"C-{i:02d}"
        assert rec["tag"] == f"tag-{i:02d}"
        resolved = b.read(rec["contract_cite"])
        assert resolved.quote == f"Unique Title {i:02d}"
        assert resolved.unit_ref == refs_by_idx[i]

    # Keyed parallel=4 run: verify zero cross-unit citation leakage and 1 materialization per distinct key (4 keys).
    counts_keyed = _track_relation_calls(monkeypatch)
    rel_keyed = b["payments"].run(
        cite_parallel,
        into="par_keyed",
        reference={"contracts": ("dept", "agency")},
        parallel=4,
        strict=True,
    )
    assert rel_keyed.summary.processed == 40
    assert rel_keyed.summary.failed == 0
    assert counts_keyed["to_arrow_table"] == 0
    assert counts_keyed["filter"] == 0

    out_keyed = {r["id"]: r for r in b["par_keyed"].to_arrow_table().to_pylist()}
    for i in range(40):
        rec = out_keyed[f"P-{i:02d}"]
        assert rec["contract_id"] == f"C-{i:02d}"
        assert b.read(rec["contract_cite"]).quote == f"Unique Title {i:02d}"
    b.close()


def test_reference_row_error_semantics_preserved(tmp_path: Path) -> None:
    b = laceleaf.open(tmp_path / "b", create=True)
    b.add_table(
        "payments",
        [
            {"id": "P-1", "dept": "Parks"},
            {"id": "P-2", "dept": None},
        ],
        key="id",
    )
    b.add_table(
        "contracts",
        [
            {"id": "C-1", "agency": "Parks", "title": "Trees"},
            {"id": "C-2", "agency": "Works", "title": "Paving"},
        ],
        key="id",
    )
    b.save_view("dept_counts", "SELECT agency, count(*) AS n FROM contracts GROUP BY agency")
    parks_ref = str(b.sql("SELECT unit_ref FROM contracts WHERE id = 'C-1'").fetchone()[0])
    works_ref = str(b.sql("SELECT unit_ref FROM contracts WHERE id = 'C-2'").fetchone()[0])

    # 1. no_unit_ref on both reference_rows() and reference_row() (including repeated calls).
    @laceleaf.tool(columns={"n": int})
    def read_no_ref_rows(row: laceleaf.Row) -> dict[str, int]:
        return {"n": len(row.reference_rows("dept_counts"))}

    with pytest.raises(LaceleafError) as exc_no_ref_rows:
        b["payments"].run(read_no_ref_rows, reference="dept_counts", strict=True)
    assert exc_no_ref_rows.value.code == "no_unit_ref"

    @laceleaf.tool(columns={"n": int})
    def read_no_ref_row(row: laceleaf.Row) -> dict[str, int]:
        row.reference_row("dept_counts", parks_ref)
        return {"n": 1}

    with pytest.raises(LaceleafError) as exc_no_ref_row:
        b["payments"].run(read_no_ref_row, reference="dept_counts", strict=True)
    assert exc_no_ref_row.value.code == "no_unit_ref"

    # Keyed reference to a view without unit_ref must still raise no_unit_ref even for NULL-key units.
    with pytest.raises(LaceleafError) as exc_no_ref_keyed:
        b["payments"].run(
            read_no_ref_rows,
            reference={"dept_counts": ("dept", "agency")},
            strict=True,
        )
    assert exc_no_ref_keyed.value.code == "no_unit_ref"

    # 2. invalid_argument for empty or non-str unit_ref.
    for bad_ref in ("", None, 123):
        @laceleaf.tool(columns={"ok": bool})
        def bad_arg(row: laceleaf.Row, _bad: Any = bad_ref) -> dict[str, bool]:
            row.reference_row("contracts", _bad)
            return {"ok": True}

        with pytest.raises(LaceleafError) as exc_invalid:
            b["payments"].run(bad_arg, reference="contracts", strict=True)
        assert exc_invalid.value.code == "invalid_argument"

    # 3. unknown_ref for nonexistent ref in unkeyed reference.
    @laceleaf.tool(columns={"ok": bool})
    def missing_ref(row: laceleaf.Row) -> dict[str, bool]:
        row.reference_row("contracts", "contracts:does-not-exist.1")
        return {"ok": True}

    with pytest.raises(LaceleafError) as exc_unknown:
        b["payments"].run(missing_ref, reference="contracts", strict=True)
    assert exc_unknown.value.code == "unknown_ref"

    # 4. unknown_ref when requesting a valid ref belonging to a DIFFERENT key in a keyed reference.
    @laceleaf.tool(columns={"ok": bool})
    def cross_key_ref(row: laceleaf.Row) -> dict[str, bool]:
        if row["id"] == "P-1":
            row.reference_row("contracts", works_ref)
        return {"ok": True}

    with pytest.raises(LaceleafError) as exc_cross_key:
        b["payments"].run(
            cross_key_ref,
            reference={"contracts": ("dept", "agency")},
            strict=True,
        )
    assert exc_cross_key.value.code == "unknown_ref"

    # 5. unknown_ref when unit's key is NULL in a keyed reference.
    @laceleaf.tool(columns={"ok": bool})
    def null_key_ref(row: laceleaf.Row) -> dict[str, bool]:
        if row["id"] == "P-2":
            row.reference_row("contracts", parks_ref)
        return {"ok": True}

    with pytest.raises(LaceleafError) as exc_null_key:
        b["payments"].run(
            null_key_ref,
            reference={"contracts": ("dept", "agency")},
            strict=True,
        )
    assert exc_null_key.value.code == "unknown_ref"

    # 6. KeyError for undeclared reference name.
    @laceleaf.tool(columns={"ok": bool})
    def undeclared_ref(row: laceleaf.Row) -> dict[str, bool]:
        row.reference_rows("not_declared")
        return {"ok": True}

    with pytest.raises(LaceleafError) as exc_keyerr:
        b["payments"].run(undeclared_ref, reference="contracts", strict=True)
    assert "KeyError" in str(exc_keyerr.value)
    b.close()


def test_reference_evidence_caches_across_lookups_and_isolates_returned_list(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    b = laceleaf.open(tmp_path / "b", create=True)
    b.add_table("payments", [{"id": f"P-{i:02d}", "idx": i} for i in range(30)], key="id")
    b.add_table(
        "contracts",
        [{"id": f"C-{i:02d}", "title": f"Clause {i:02d} text"} for i in range(15)],
        key="id",
    )

    @laceleaf.tool(columns={"label": str})
    def tag_contract(row: laceleaf.Row) -> dict[str, Any]:
        return {"label": str(row["id"]), "cite": row.cite(field="title")}

    b["contracts"].run(tag_contract, into="contract_tags", strict=True)
    tag_refs = [str(r[0]) for r in b.sql("SELECT unit_ref FROM contract_tags ORDER BY id").fetchall()]

    @laceleaf.tool(columns={"ev_count": int})
    def read_evidence(row: laceleaf.Row) -> dict[str, Any]:
        idx = int(row["idx"])
        ev1 = row.evidence("contract_tags", tag_refs[idx % len(tag_refs)])
        ev2 = row.evidence("contract_tags", tag_refs[(idx + 1) % len(tag_refs)])
        ev_missing = row.evidence("contract_tags", "contract_tags:missing.1")
        assert len(ev1) == 1 and len(ev2) == 1 and ev_missing == []
        # Mutating returned list must not affect future calls.
        saved_cite = ev1[0]
        ev1.append("poison-cite")
        assert row.evidence("contract_tags", tag_refs[idx % len(tag_refs)]) == [saved_cite]
        return {"ev_count": len(ev2), "cite": [saved_cite, ev2[0]]}

    counts = _track_relation_calls(monkeypatch)
    rel = b["payments"].run(read_evidence, into="ev_out", reference="contract_tags", strict=True)
    assert rel.summary.processed == 30
    assert rel.summary.failed == 0
    assert counts["filter"] == 0
    assert counts["fetchall"] + counts["to_arrow_table"] == 1
    b.close()


def test_reference_cache_does_not_bleed_across_separate_runs(tmp_path: Path) -> None:
    b = laceleaf.open(tmp_path / "b", create=True)
    b.add_table("payments", [{"id": "P-1"}], key="id")
    b.add_table("contracts", [{"id": "C-1", "title": "Version One"}], key="id")

    @laceleaf.tool(columns={"title": str, "contract_cite": laceleaf.Citation})
    def read_title(row: laceleaf.Row) -> dict[str, Any]:
        c = row.reference_rows("contracts")[0]
        looked = row.reference_row("contracts", c.ref)
        return {"title": str(looked["title"]), "contract_cite": looked.cite(field="title")}

    b["payments"].run(read_title, into="titles", reference="contracts", strict=True)
    assert b.sql("SELECT title FROM titles").fetchone()[0] == "Version One"

    b.add_table("contracts", [{"id": "C-1", "title": "Version Two"}], key="id", mode="append")
    b["payments"].run(read_title, into="titles", reference="contracts", strict=True)
    assert b.sql("SELECT title FROM titles").fetchone()[0] == "Version Two"
    b.close()


def test_keyed_reference_cache_preserves_duckdb_collation(tmp_path: Path) -> None:
    b = laceleaf.open(tmp_path / "b", create=True)
    b.add_table(
        "payments",
        [
            {"id": "P-1", "dept": "ACME"},
            {"id": "P-2", "dept": "ACME"},
        ],
        key="id",
    )
    b.add_table(
        "contracts",
        [
            {"id": "C-1", "agency": "acme", "title": "Widget Deal"},
            {"id": "C-2", "agency": "other", "title": "Other Deal"},
        ],
        key="id",
    )
    b.save_view(
        "lookup",
        "SELECT unit_ref, id, agency COLLATE NOCASE AS agency, title FROM contracts",
    )
    expected_ref = str(b.sql("SELECT unit_ref FROM contracts WHERE id = 'C-1'").fetchone()[0])

    @laceleaf.tool(columns={"contract_id": str, "agency": str, "title": str})
    def check_collation(row: laceleaf.Row) -> dict[str, Any]:
        raw = row.reference["lookup"].fetchall()
        scoped = row.reference_rows("lookup")
        looked = row.reference_row("lookup", expected_ref)
        assert len(raw) == 1
        assert len(scoped) == 1
        assert scoped[0]["id"] == "C-1"
        assert scoped[0]["agency"] == "acme"
        assert looked["id"] == "C-1"
        assert looked["agency"] == "acme"
        return {
            "contract_id": str(looked["id"]),
            "agency": str(looked["agency"]),
            "title": str(looked["title"]),
        }

    rel = b["payments"].run(
        check_collation,
        into="collation_out",
        reference={"lookup": ("dept", "agency")},
        strict=True,
    )
    assert rel.summary.processed == 2
    assert rel.summary.failed == 0
    rows = {r["id"]: r for r in b["collation_out"].to_arrow_table().to_pylist()}
    for pid in ("P-1", "P-2"):
        assert rows[pid]["contract_id"] == "C-1"
        assert rows[pid]["agency"] == "acme"
        assert rows[pid]["title"] == "Widget Deal"
    b.close()


def test_keyed_reference_cache_materializes_per_requested_key_without_full_scan(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    b = laceleaf.open(tmp_path / "b", create=True)
    b.add_table(
        "payments",
        [{"id": f"P-{i:02d}", "dept": "D-0"} for i in range(20)],
        key="id",
    )
    b.add_table(
        "contracts",
        [
            {"id": f"C-{d:02d}-{j}", "agency": f"D-{d}", "title": f"Agency {d} Item {j}"}
            for d in range(20)
            for j in range(5)
        ],
        key="id",
    )

    @laceleaf.tool(columns={"count": int, "contract_cite": laceleaf.Citation})
    def match_single_agency(row: laceleaf.Row) -> dict[str, Any]:
        scoped = row.reference_rows("contracts")
        assert len(scoped) == 5
        looked = [row.reference_row("contracts", r.ref) for r in scoped]
        assert [r["id"] for r in looked] == [r["id"] for r in scoped]
        return {
            "count": len(looked),
            "contract_cite": looked[0].cite(field="title"),
        }

    counts = _track_relation_calls(monkeypatch)
    rel = b["payments"].run(
        match_single_agency,
        into="single_agency_out",
        reference={"contracts": ("dept", "agency")},
        strict=True,
    )
    assert rel.summary.processed == 20
    assert rel.summary.failed == 0
    # Keyed references reuse window-joined `sides` with zero extra DuckDB Relation materializations.
    assert counts["to_arrow_table"] == 0
    assert counts["filter"] == 0
    assert counts["rows_materialized"] == 0
    b.close()
