"""Tests for Perf #11: batched keyed `reference_rows()` window prefetch with adaptive sub-batching."""
from __future__ import annotations

import threading
from decimal import Decimal
from pathlib import Path
from typing import Any

import pyarrow as pa
import pytest
from conftest import make_pdf, make_wav
from read_spy import ReadLog, spy_reads

import laceleaf
import laceleaf.relation as relation_mod


def _track_relation_calls(monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    """Count DuckDB Relation materializations, materialized rows, and filters during a run."""
    counts = {"to_arrow_table": 0, "rows_materialized": 0, "filter": 0, "fetchall": 0}
    lock = threading.Lock()
    orig_wrap = relation_mod._wrap_relation_method
    orig_filter = relation_mod.Relation.filter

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

    monkeypatch.setattr(relation_mod, "_wrap_relation_method", counting_wrap)
    monkeypatch.setattr(relation_mod.Relation, "filter", counting_filter)
    return counts


def test_1000_distinct_keyed_reference_lookups_batched_with_citation_and_order_parity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """1,000 units with 1,000 distinct keyed lookups run in O(log N) DuckDB queries with exact row/order/citation parity."""
    b = laceleaf.open(tmp_path / "b", create=True)
    b.add_table(
        "payments",
        [{"id": f"P-{i:04d}", "dept": f"D-{i:04d}"} for i in range(1000)],
        key="id",
    )
    b.add_table(
        "contracts",
        [
            {"id": f"C-{i:04d}-{j}", "agency": f"D-{i:04d}", "title": f"Dept {i:04d} Clause {j}"}
            for i in range(1000)
            for j in range(2)
        ],
        key="id",
    )

    @laceleaf.tool(columns={"ids": str, "first_cite": laceleaf.Citation})
    def match_dept(row: laceleaf.Row) -> dict[str, Any]:
        scoped = row.reference_rows("contracts")
        assert len(scoped) == 2
        looked = [row.reference_row("contracts", r.ref) for r in scoped]
        assert [r["id"] for r in looked] == [r["id"] for r in scoped]
        return {
            "ids": ",".join(str(r["id"]) for r in looked),
            "first_cite": looked[0].cite(field="title"),
        }

    counts = _track_relation_calls(monkeypatch)
    rel = b["payments"].run(
        match_dept,
        into="matched_serial",
        reference={"contracts": ("dept", "agency")},
        strict=True,
    )
    assert rel.summary.processed == 1000
    assert rel.summary.failed == 0
    # Keyed references reuse window-joined `sides` from `run.inputs` with zero extra Relation queries.
    assert counts["to_arrow_table"] == 0
    assert counts["filter"] == 0
    assert counts["rows_materialized"] == 0

    rows = {r["id"]: r for r in b["matched_serial"].to_arrow_table().to_pylist()}
    assert len(rows) == 1000
    for idx in (0, 1, 250, 500, 999):
        rec = rows[f"P-{idx:04d}"]
        assert rec["ids"] == f"C-{idx:04d}-0,C-{idx:04d}-1"
        resolved = b.read(rec["first_cite"])
        assert resolved.quote == f"Dept {idx:04d} Clause 0"

    counts_par = _track_relation_calls(monkeypatch)
    rel_par = b["payments"].run(
        match_dept,
        into="matched_par",
        reference={"contracts": ("dept", "agency")},
        parallel=4,
        strict=True,
    )
    assert rel_par.summary.processed == 1000 and rel_par.summary.failed == 0
    assert counts_par["to_arrow_table"] <= 20
    par_rows = {r["id"]: r for r in b["matched_par"].to_arrow_table().to_pylist()}
    assert {k: v["ids"] for k, v in par_rows.items()} == {k: v["ids"] for k, v in rows.items()}

    @laceleaf.tool(columns={"ids": str, "first_cite": laceleaf.Citation})
    def match_batch(batch: laceleaf.Batch) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for row in batch:
            scoped = row.reference_rows("contracts")
            out.append(
                row.result(
                    ids=",".join(str(r["id"]) for r in scoped),
                    first_cite=scoped[0].cite(field="title"),
                )
            )
        return out

    counts_batch = _track_relation_calls(monkeypatch)
    rel_batch = b["payments"].run(
        match_batch,
        into="matched_batch",
        reference={"contracts": ("dept", "agency")},
        batch=100,
        strict=True,
    )
    assert rel_batch.summary.processed == 1000 and rel_batch.summary.failed == 0
    assert counts_batch["to_arrow_table"] <= 15
    batch_rows = {r["id"]: r for r in b["matched_batch"].to_arrow_table().to_pylist()}
    assert {k: v["ids"] for k, v in batch_rows.items()} == {k: v["ids"] for k, v in rows.items()}
    b.close()


def test_sparse_limit_2_and_sparse_10_of_1000_avoid_full_table_overfetch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sparse limit(2) does zero prefetch; sparse 10-of-1,000 shrinks prefetch instead of loading all 1,000 keys."""
    b = laceleaf.open(tmp_path / "b", create=True)
    b.add_table(
        "payments",
        [{"id": f"P-{i:05d}", "dept": f"D-{i:05d}", "need": (i % 100 == 0)} for i in range(1000)],
        key="id",
    )
    b.add_table(
        "contracts",
        [{"id": f"C-{i:05d}", "agency": f"D-{i:05d}", "title": f"Big Ref {i:05d}"} for i in range(1000)],
        key="id",
    )

    @laceleaf.tool(columns={"title": str})
    def lookup_one(row: laceleaf.Row) -> dict[str, Any]:
        scoped = row.reference_rows("contracts")
        return {"title": str(scoped[0]["title"]) if scoped else ""}

    counts = _track_relation_calls(monkeypatch)
    res = (
        b["payments"]
        .order("id")
        .limit(2)
        .run(lookup_one, reference={"contracts": ("dept", "agency")}, strict=True)
    )
    assert res.processed == 2
    # The run materializes its 2-row selection once (1 call, 2 rows); keyed reference reuses `sides` (0 extra queries).
    assert counts["to_arrow_table"] == 1
    assert counts["filter"] == 0
    assert counts["rows_materialized"] == 2
    assert [r["title"] for r in res] == ["Big Ref 00000", "Big Ref 00001"]

    @laceleaf.tool(columns={"title": str})
    def lookup_sparse(row: laceleaf.Row) -> dict[str, Any]:
        if not row["need"]:
            return {"title": ""}
        scoped = row.reference_rows("contracts")
        return {"title": str(scoped[0]["title"]) if scoped else ""}

    counts_sparse = _track_relation_calls(monkeypatch)
    rel_sparse = (
        b["payments"]
        .order("id")
        .run(lookup_sparse, into="sparse_out", reference={"contracts": ("dept", "agency")}, strict=True)
    )
    assert rel_sparse.summary.processed == 1000 and rel_sparse.summary.failed == 0
    # The 1,000-row selection is materialized once. Reference rows on top of it: adaptive hit-feedback shrinks
    # unused prefetch (32 -> 16 -> 8 -> single-key): <= 70 rows out of 1,000.
    assert counts_sparse["rows_materialized"] <= 1000 + 80
    got = dict(b.sql("SELECT id, title FROM sparse_out WHERE title != ''").fetchall())
    assert len(got) == 10
    for i in range(0, 1000, 100):
        assert got[f"P-{i:05d}"] == f"Big Ref {i:05d}"
    b.close()


def test_high_fanout_sub_batching_splits_on_overflow_and_falls_back_when_tiny(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """High-fanout overflow splits into smaller sub-batches instead of disabling prefetch; tiny overflow falls back cleanly."""
    b = laceleaf.open(tmp_path / "b", create=True)
    # 1. 100 keys x 50 rows/key = 5,000 rows; cap=1,000 forces 32-key batch (1,600 rows) to overflow -> halve to 16 (800 rows).
    b.add_table("payments", [{"id": f"P-{i:03d}", "dept": f"D-{i:03d}"} for i in range(100)], key="id")
    b.add_table(
        "contracts",
        [
            {"id": f"C-{i:03d}-{j:02d}", "agency": f"D-{i:03d}", "seq": j}
            for i in range(100)
            for j in range(50)
        ],
        key="id",
    )

    @laceleaf.tool(columns={"count": int, "first_id": str, "last_id": str})
    def count_fanout(row: laceleaf.Row) -> dict[str, Any]:
        scoped = row.reference_rows("contracts")
        return {
            "count": len(scoped),
            "first_id": str(scoped[0]["id"]),
            "last_id": str(scoped[-1]["id"]),
        }

    counts = _track_relation_calls(monkeypatch)
    rel = b["payments"].order("id").run(
        count_fanout,
        into="fanout_out",
        reference={"contracts": ("dept", "agency")},
        strict=True,
    )
    assert rel.summary.processed == 100 and rel.summary.failed == 0
    # 1 single-key + 1 overflow + 6 batches of 16 keys + 3 tail single-keys = 11 queries (NOT 100).
    assert counts["to_arrow_table"] <= 14
    rows = {r["id"]: r for r in b["fanout_out"].to_arrow_table().to_pylist()}
    for i in range(100):
        rec = rows[f"P-{i:03d}"]
        assert rec["count"] == 50
        assert rec["first_id"] == f"C-{i:03d}-00"
        assert rec["last_id"] == f"C-{i:03d}-49"

    # 2. When even < 8 keys overflow, discards truncated rows and falls back to single-key filter cleanly.
    b.add_table("small_pay", [{"id": f"S-{i:02d}", "dept": f"D-{i:02d}"} for i in range(15)], key="id")
    b.add_table(
        "small_ref",
        [{"id": f"R-{i:02d}-{j}", "agency": f"D-{i:02d}"} for i in range(15) for j in range(4)],
        key="id",
    )

    @laceleaf.tool(columns={"count": int, "ids": str})
    def count_small(row: laceleaf.Row) -> dict[str, Any]:
        scoped = row.reference_rows("small_ref")
        return {"count": len(scoped), "ids": ",".join(str(r["id"]) for r in scoped)}

    rel2 = b["small_pay"].run(
        count_small,
        into="tiny_overflow_out",
        reference={"small_ref": ("dept", "agency")},
        strict=True,
    )
    assert rel2.summary.processed == 15 and rel2.summary.failed == 0
    rows2 = {r["id"]: r for r in b["tiny_overflow_out"].to_arrow_table().to_pylist()}
    for i in range(15):
        assert rows2[f"S-{i:02d}"]["count"] == 4
        assert rows2[f"S-{i:02d}"]["ids"] == ",".join(f"R-{i:02d}-{j}" for j in range(4))
    b.close()


def test_single_key_over_65536_rows_cached_once_per_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A keyed lookup returning > 65,536 rows is cached once in the per-run dict without requerying."""
    b = laceleaf.open(tmp_path / "b", create=True)
    n_big = 70_000
    b.add_table("units", [{"id": f"U-{i:02d}", "dept": "MEGA"} for i in range(8)], key="id")
    b.add_table(
        "mega_ref",
        pa.table({"id": [f"M-{i}" for i in range(n_big)], "agency": ["MEGA"] * n_big}),
        key="id",
    )

    @laceleaf.tool(columns={"n": int})
    def count_mega(row: laceleaf.Row) -> dict[str, Any]:
        return {"n": len(row.reference_rows("mega_ref"))}

    counts = _track_relation_calls(monkeypatch)
    rel = b["units"].run(
        count_mega,
        into="mega_out",
        reference={"mega_ref": ("dept", "agency")},
        strict=True,
    )
    assert rel.summary.processed == 8 and rel.summary.failed == 0
    assert counts["to_arrow_table"] == 0
    assert counts["rows_materialized"] == 0
    assert all(n == n_big for (n,) in b.sql("SELECT n FROM mega_out").fetchall())
    b.close()


def test_null_missing_composite_and_mixed_type_keys(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NULL, missing, composite STRUCT, and mixed numeric/VARCHAR keys preserve exact DuckDB semantics."""
    b = laceleaf.open(tmp_path / "b", create=True)

    b.add_table(
        "pay_num",
        pa.table({"id": [f"PN-{i:02d}" for i in range(22)], "k_int": [*range(1, 21), 999, None]}),
        key="id",
    )
    b.add_table(
        "ref_dbl",
        pa.table({"id": [f"RD-{i:02d}" for i in range(20)], "k_dbl": [float(i) for i in range(1, 21)], "val": [f"dbl-{i}" for i in range(1, 21)]}),
        key="id",
    )
    b.add_table(
        "ref_dec",
        pa.table(
            {
                "id": [f"RM-{i:02d}" for i in range(20)],
                "k_dec": pa.array([Decimal(f"{i}.00") for i in range(1, 21)], type=pa.decimal128(10, 2)),
                "val": [f"dec-{i}" for i in range(1, 21)],
            }
        ),
        key="id",
    )
    b.add_table(
        "ref_str",
        pa.table({"id": [f"RT-{i:02d}" for i in range(20)], "k_str": [str(i) for i in range(1, 21)], "val": [f"str-{i}" for i in range(1, 21)]}),
        key="id",
    )

    @laceleaf.tool(columns={"dbl": str, "dec": str, "txt": str})
    def match_mixed(row: laceleaf.Row) -> dict[str, Any]:
        d_rows, m_rows, s_rows = row.reference_rows("ref_dbl"), row.reference_rows("ref_dec"), row.reference_rows("ref_str")
        return {
            "dbl": str(d_rows[0]["val"]) if d_rows else "none",
            "dec": str(m_rows[0]["val"]) if m_rows else "none",
            "txt": str(s_rows[0]["val"]) if s_rows else "none",
        }

    counts_num = _track_relation_calls(monkeypatch)
    rel_num = b["pay_num"].run(
        match_mixed,
        into="out_num",
        reference={"ref_dbl": ("k_int", "k_dbl"), "ref_dec": ("k_int", "k_dec"), "ref_str": ("k_int", "k_str")},
        strict=True,
    )
    assert rel_num.summary.processed == 22 and rel_num.summary.failed == 0
    assert counts_num["to_arrow_table"] <= 6
    got_num = {r["id"]: r for r in b["out_num"].to_arrow_table().to_pylist()}
    for i in range(1, 21):
        rec = got_num[f"PN-{i - 1:02d}"]
        assert (rec["dbl"], rec["dec"], rec["txt"]) == (f"dbl-{i}", f"dec-{i}", f"str-{i}")
    assert (got_num["PN-20"]["dbl"], got_num["PN-20"]["dec"], got_num["PN-20"]["txt"]) == ("none", "none", "none")
    assert (got_num["PN-21"]["dbl"], got_num["PN-21"]["dec"], got_num["PN-21"]["txt"]) == ("none", "none", "none")

    struct_keys: list[dict[str, Any] | None] = [
        {"dept": "D-0", "year": 2020},
        {"dept": "D-NULL", "year": None},
        {"dept": "D-MISS", "year": 2099},
        None,
    ]
    b.add_table("pay_struct", pa.table({"id": [f"PS-{i}" for i in range(4)], "ck": pa.array(struct_keys)}), key="id")
    b.add_table(
        "ref_struct",
        pa.table({"id": ["RS-0", "RS-1"], "ck": pa.array(struct_keys[:2]), "label": ["m0", "m1"]}),
        key="id",
    )

    @laceleaf.tool(columns={"label": str})
    def match_struct(row: laceleaf.Row) -> dict[str, Any]:
        scoped = row.reference_rows("ref_struct")
        return {"label": str(scoped[0]["label"]) if scoped else "none"}

    rel_s = b["pay_struct"].run(match_struct, into="out_struct", reference={"ref_struct": "ck"}, strict=True)
    assert rel_s.summary.processed == 4 and rel_s.summary.failed == 0
    assert dict(b.sql("SELECT id, label FROM out_struct").fetchall()) == {
        "PS-0": "m0",
        "PS-1": "m1",
        "PS-2": "none",
        "PS-3": "none",
    }
    b.close()


def test_nan_collation_and_selection_keys(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Float NaN, COLLATE NOCASE views, and grouped Selection keyed lookups preserve exact parity."""
    b = laceleaf.open(tmp_path / "b", create=True)
    b.add_table(
        "pay_nan",
        pa.table({"id": [f"PF-{i:02d}" for i in range(15)] + ["PF-NAN"], "kf": [float(i) for i in range(15)] + [float("nan")]}),
        key="id",
    )
    b.add_table(
        "ref_nan",
        pa.table({"id": [f"RF-{i:02d}" for i in range(15)], "kf": [float(i) for i in range(15)], "val": [f"f-{i}" for i in range(15)]}),
        key="id",
    )

    @laceleaf.tool(columns={"val": str})
    def match_nan(row: laceleaf.Row) -> dict[str, Any]:
        scoped = row.reference_rows("ref_nan")
        return {"val": str(scoped[0]["val"]) if scoped else "none"}

    rel_nan = b["pay_nan"].run(match_nan, into="out_nan", reference={"ref_nan": "kf"}, strict=True)
    assert rel_nan.summary.processed == 16 and rel_nan.summary.failed == 0
    got_nan = dict(b.sql("SELECT id, val FROM out_nan").fetchall())
    assert (got_nan["PF-00"], got_nan["PF-14"], got_nan["PF-NAN"]) == ("f-0", "f-14", "none")

    b.add_table("pay_case", [{"id": f"PC-{i:02d}", "dept": f"AGENCY-{i:02d}"} for i in range(20)], key="id")
    b.add_table("ref_case_raw", [{"id": f"RC-{i:02d}", "agency": f"agency-{i:02d}", "val": f"ok-{i:02d}"} for i in range(20)], key="id")
    b.save_view("ref_case", "SELECT unit_ref, id, agency COLLATE NOCASE AS agency, val FROM ref_case_raw")

    @laceleaf.tool(columns={"val": str})
    def match_case(row: laceleaf.Row) -> dict[str, Any]:
        scoped = row.reference_rows("ref_case")
        return {"val": str(scoped[0]["val"]) if scoped else "none"}

    counts_case = _track_relation_calls(monkeypatch)
    rel_case = b["pay_case"].run(match_case, into="out_case", reference={"ref_case": ("dept", "agency")}, strict=True)
    assert rel_case.summary.processed == 20 and rel_case.summary.failed == 0
    assert counts_case["to_arrow_table"] <= 3
    got_case = dict(b.sql("SELECT id, val FROM out_case").fetchall())
    for i in range(20):
        assert got_case[f"PC-{i:02d}"] == f"ok-{i:02d}"

    @laceleaf.tool(columns={"val": str}, input="selection")
    def match_group(sel: laceleaf.Selection) -> list[dict[str, Any]]:
        scoped = sel.reference_rows("ref_case")
        return [{"val": str(scoped[0]["val"]) if scoped else "none"}]

    counts_sel = _track_relation_calls(monkeypatch)
    rel_sel = b["pay_case"].per("dept").run(match_group, into="out_sel", reference={"ref_case": ("dept", "agency")}, strict=True)
    assert rel_sel.summary.processed == 20 and rel_sel.summary.failed == 0
    assert counts_sel["to_arrow_table"] <= 3
    got_sel = dict(b.sql("SELECT dept, val FROM out_sel").fetchall())
    for i in range(20):
        assert got_sel[f"AGENCY-{i:02d}"] == f"ok-{i:02d}"
    b.close()


def test_keyed_reference_prefetch_avoids_synthetic_ordinal_collision(tmp_path: Path) -> None:
    """Codex #6627: saved view exposing _laceleaf_ref_rord (any case) works as both join key and payload column."""
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("docs", [{"id": i} for i in range(20)], key="id")
        b.add_table("src", [{"id": i, "k": i + 500} for i in range(20)], key="id")
        b.save_view(
            "ref_collision",
            "SELECT unit_ref, id, id + 500 AS _laceleaf_ref_rord, id + 900 AS _LACELEAF_REF_KIDX FROM docs",
        )

        # 1. _laceleaf_ref_rord used directly as the join key (case-insensitively) AND read as payload
        @laceleaf.tool(columns={"got_id": int, "got_ord": int, "got_kidx": int})
        def join_on_rord(r: laceleaf.Row) -> dict[str, int]:
            matches = r.reference_rows("ref_collision")
            assert len(matches) == 1
            return {
                "got_id": int(matches[0]["id"]),
                "got_ord": int(matches[0]["_laceleaf_ref_rord"]),
                "got_kidx": int(matches[0]["_LACELEAF_REF_KIDX"]),
            }

        rel1 = b["src"].order("id").run(
            join_on_rord,
            into="out_key",
            reference={"ref_collision": ("k", "_laceleaf_ref_rord")},
            strict=True,
        )
        assert rel1.summary.processed == 20 and rel1.summary.failed == 0
        rows1 = b.sql("SELECT got_id, got_ord, got_kidx FROM out_key ORDER BY got_id").fetchall()
        assert rows1 == [(i, i + 500, i + 900) for i in range(20)]

        # 2. Joining on id while reading _laceleaf_ref_rord and _LACELEAF_REF_KIDX as payload columns
        @laceleaf.tool(columns={"got_ord": int, "got_kidx": int})
        def join_on_id(r: laceleaf.Row) -> dict[str, int]:
            matches = r.reference_rows("ref_collision")
            assert len(matches) == 1
            return {
                "got_ord": int(matches[0]["_laceleaf_ref_rord"]),
                "got_kidx": int(matches[0]["_LACELEAF_REF_KIDX"]),
            }

        rel2 = b["src"].order("id").run(
            join_on_id,
            into="out_payload",
            reference={"ref_collision": "id"},
            strict=True,
        )
        assert rel2.summary.processed == 20 and rel2.summary.failed == 0
        rows2 = b.sql("SELECT got_ord, got_kidx FROM out_payload ORDER BY got_ord").fetchall()
        assert rows2 == [(i + 500, i + 900) for i in range(20)]


class _OwnerQueries:
    def __init__(self, log: ReadLog) -> None:
        self._log = log

    def __getitem__(self, name: str) -> int:
        assert name == "owner_queries"
        return len(self._log.queries("WHERE unit_ref = "))


def _track_owner_queries(monkeypatch: pytest.MonkeyPatch, bucket: laceleaf.Bucket) -> _OwnerQueries:
    """Count per-unit owner key SQL lookups (`WHERE unit_ref = ...`) issued on the bucket's read cursors."""
    return _OwnerQueries(spy_reads(monkeypatch, bucket))


def test_page_owner_key_skips_prefetch_owner_queries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Page units keyed on owner-file `sha256` run no extra prefetch owner queries, while in-memory `file` prefetches."""
    with laceleaf.open(tmp_path / "b", create=True) as b:
        pdf_dir = tmp_path / "pdfs"
        pdf_dir.mkdir()
        n_pdfs = 45
        for i in range(n_pdfs):
            make_pdf(pdf_dir / f"doc_{i:03d}.pdf", [f"Unique PDF body {i:03d}"])
        b.add_files("files", pdf_dir)

        file_rows = b.sql("SELECT file, sha256 FROM files ORDER BY file").fetchall()
        assert len(file_rows) == n_pdfs
        expected_by_file = {str(f): f"meta-{i:03d}" for i, (f, _) in enumerate(file_rows)}
        b.add_table(
            "file_meta",
            [
                {"id": f"FM-{i:03d}", "file": str(f), "sha256": str(s), "label": f"meta-{i:03d}"}
                for i, (f, s) in enumerate(file_rows)
            ],
            key="id",
        )

        @laceleaf.tool(columns={"label": str})
        def tag_page(page: laceleaf.Page) -> dict[str, str]:
            scoped = page.reference_rows("file_meta")
            assert len(scoped) == 1
            return {"label": str(scoped[0]["label"])}

        # 1. Page keyed on owner-file `sha256`: zero per-unit owner queries (reuses batched owner join in `sides`).
        owner_counts_sha = _track_owner_queries(monkeypatch, b)
        rel_sha = b.pages("files").run(
            tag_page,
            into="page_by_sha",
            reference={"file_meta": "sha256"},
            strict=True,
        )
        assert rel_sha.summary.processed == n_pdfs and rel_sha.summary.failed == 0
        assert owner_counts_sha["owner_queries"] == 0
        assert dict(b.sql("SELECT file, label FROM page_by_sha").fetchall()) == expected_by_file

        # 2. Page keyed on in-memory `file`: 0 owner queries and batched prefetch stays active.
        owner_counts_file = _track_owner_queries(monkeypatch, b)
        rel_counts_file = _track_relation_calls(monkeypatch)
        rel_file = b.pages("files").run(
            tag_page,
            into="page_by_file",
            reference={"file_meta": "file"},
            strict=True,
        )
        assert rel_file.summary.processed == n_pdfs and rel_file.summary.failed == 0
        assert owner_counts_file["owner_queries"] == 0
        assert rel_counts_file["to_arrow_table"] <= 4
        assert dict(b.sql("SELECT file, label FROM page_by_file").fetchall()) == expected_by_file


def test_chunk_owner_key_skips_prefetch_owner_queries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Chunk units keyed on non-key owner column `dept` run no extra prefetch owner queries, while `chunk.keys` prefetches."""
    with laceleaf.open(tmp_path / "b", create=True) as b:
        n_docs = 25
        b.add_table(
            "docs",
            [
                {"id": f"D-{i:03d}", "dept": f"DEPT-{i:03d}", "body": f"part0-{i:03d} part1-{i:03d}"}
                for i in range(n_docs)
            ],
            key="id",
        )
        b.add_table(
            "dept_meta",
            [
                {"id": f"DM-{i:03d}", "doc_id": f"D-{i:03d}", "dept": f"DEPT-{i:03d}", "label": f"dept-label-{i:03d}"}
                for i in range(n_docs)
            ],
            key="id",
        )
        expected_by_doc = {f"D-{i:03d}": f"dept-label-{i:03d}" for i in range(n_docs)}

        @laceleaf.tool(columns={"doc_id": str, "label": str})
        def tag_chunk(chunk: laceleaf.Chunk) -> dict[str, str]:
            scoped = chunk.reference_rows("dept_meta")
            assert len(scoped) == 1
            return {"doc_id": str(chunk.keys["id"]), "label": str(scoped[0]["label"])}

        # 1. Chunk keyed on non-key owner column `dept`: zero per-unit owner queries (reuses batched owner join in `sides`).
        owner_counts_dept = _track_owner_queries(monkeypatch, b)
        rel_dept = b.chunks("docs", field="body", chars=10).run(
            tag_chunk,
            into="chunk_by_dept",
            reference={"dept_meta": "dept"},
            strict=True,
        )
        n_chunks = rel_dept.summary.processed
        assert n_chunks == n_docs * 2 and rel_dept.summary.failed == 0
        assert owner_counts_dept["owner_queries"] == 0
        got_dept = b.sql("SELECT doc_id, label FROM chunk_by_dept").fetchall()
        assert len(got_dept) == n_chunks
        assert all(expected_by_doc[doc_id] == label for doc_id, label in got_dept)

        # 2. Chunk keyed on parent key `id` carried in `chunk.keys`: 0 owner queries and batched prefetch stays active.
        owner_counts_id = _track_owner_queries(monkeypatch, b)
        rel_counts_id = _track_relation_calls(monkeypatch)
        rel_id = b.chunks("docs", field="body", chars=10).run(
            tag_chunk,
            into="chunk_by_id",
            reference={"dept_meta": ("id", "doc_id")},
            strict=True,
        )
        assert rel_id.summary.processed == n_chunks and rel_id.summary.failed == 0
        assert owner_counts_id["owner_queries"] == 0
        assert rel_counts_id["to_arrow_table"] <= 4
        got_id = b.sql("SELECT doc_id, label FROM chunk_by_id").fetchall()
        assert len(got_id) == n_chunks
        assert all(expected_by_doc[doc_id] == label for doc_id, label in got_id)


def test_owner_key_multipage_pdf_citations_row_and_invalidation(
    tmp_path: Path,
) -> None:
    """Multi-page PDFs keyed on owner `sha256` support reference citations, .row(), status, and selective invalidation."""
    with laceleaf.open(tmp_path / "b", create=True) as b:
        pdf_dir = tmp_path / "pdfs"
        pdf_dir.mkdir()
        make_pdf(pdf_dir / "two.pdf", ["Two p1", "Two p2"])
        make_pdf(pdf_dir / "three.pdf", ["Three p1", "Three p2", "Three p3"])
        b.add_files("files", pdf_dir)
        file_rows = b.sql("SELECT file, sha256 FROM files ORDER BY file").fetchall()
        by_file = {str(f): str(s) for f, s in file_rows}
        b.add_table(
            "file_meta",
            [
                {"id": "M-three", "sha256": by_file["three.pdf"], "label": "lbl-three"},
                {"id": "M-two", "sha256": by_file["two.pdf"], "label": "lbl-two"},
            ],
            key="id",
        )

        @laceleaf.tool(columns={"label": str, "rel_count": int, "ref_cite": laceleaf.Citation})
        def tag_page(page: laceleaf.Page) -> dict[str, Any]:
            scoped = page.reference_rows("file_meta")
            assert len(scoped) == 1
            rel_n = len(page.reference["file_meta"].fetchall())
            return {"label": str(scoped[0]["label"]), "rel_count": rel_n, "ref_cite": scoped[0].cite(field="label")}

        rel_pages = b.pages("files").run(
            tag_page,
            into="mp_pages",
            reference={"file_meta": "sha256"},
            strict=True,
        )
        assert rel_pages.summary.processed == 5 and rel_pages.summary.failed == 0
        got_pages = b.sql("SELECT file, page, label, rel_count FROM mp_pages ORDER BY file, page").fetchall()
        assert got_pages == [
            ("three.pdf", 1, "lbl-three", 1),
            ("three.pdf", 2, "lbl-three", 1),
            ("three.pdf", 3, "lbl-three", 1),
            ("two.pdf", 1, "lbl-two", 1),
            ("two.pdf", 2, "lbl-two", 1),
        ]
        # Status view reflects recorded owner refk: every page is done (not falsely out_of_date).
        assert b.sql("SELECT DISTINCT state FROM mp_pages_status").fetchall() == [("done",)]
        assert b.pages("files").plan(tag_page, into="mp_pages", reference={"file_meta": "sha256"}).to_run == 0

        # Held .row() resolves owner key sha256 too.
        pages_rel = b.pages("files").order("file, page")
        first_page_ref = str(pages_rel.project("unit_ref").fetchone()[0])
        held_page = pages_rel.row(first_page_ref, reference={"file_meta": "sha256"})
        assert held_page is not None
        assert [r["label"] for r in held_page.reference_rows("file_meta")] == ["lbl-three"]

        # Updating only `three.pdf`'s metadata invalidates and reruns ONLY its 3 pages.
        b.add_table(
            "file_meta",
            [{"id": "M-three", "sha256": by_file["three.pdf"], "label": "lbl-three-v2"}],
            key="id",
        )
        st_rows = dict(
            b.sql("SELECT file, count(*) FROM mp_pages_status WHERE state = 'out_of_date' GROUP BY file").fetchall()
        )
        assert st_rows == {"three.pdf": 3}
        plan_pages = b.pages("files").plan(tag_page, into="mp_pages", reference={"file_meta": "sha256"})
        assert plan_pages.to_run == 3 and plan_pages.reused == 2
        rel_pages2 = b.pages("files").run(
            tag_page,
            into="mp_pages",
            reference={"file_meta": "sha256"},
            strict=True,
        )
        assert rel_pages2.summary.processed == 3 and rel_pages2.summary.reused == 2 and rel_pages2.summary.failed == 0
        assert dict(b.sql("SELECT DISTINCT file, label FROM mp_pages").fetchall()) == {
            "three.pdf": "lbl-three-v2",
            "two.pdf": "lbl-two",
        }


def test_owner_key_multichunk_clips_and_text_chunks(tmp_path: Path) -> None:
    """Owner-resolved keyed references work across multi-chunk batches/preview/parallel, clips, and text-file chunks."""
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table(
            "docs",
            [
                {"id": "D-1", "dept": "A", "body": "aaaaabbbbbccccc"},
                {"id": "D-2", "dept": "B", "body": "dddddeeeee"},
                {"id": "D-3", "dept": None, "body": "fffffggggg"},
            ],
            key="id",
        )
        b.add_table(
            "dept_meta",
            [
                {"id": "DM-A", "dept": "A", "label": "alpha"},
                {"id": "DM-B", "dept": "B", "label": "beta"},
            ],
            key="id",
        )

        @laceleaf.tool(columns={"doc_id": str, "label": str, "ref_cite": laceleaf.Citation})
        def tag_chunk_batch(batch: laceleaf.Batch) -> list[dict[str, Any]]:
            out: list[dict[str, Any]] = []
            for ch in batch:
                scoped = ch.reference_rows("dept_meta")
                if scoped:
                    assert len(ch.reference["dept_meta"].fetchall()) == 1
                    out.append(
                        ch.result(
                            doc_id=str(ch.keys["id"]),
                            label=str(scoped[0]["label"]),
                            ref_cite=scoped[0].cite(field="label"),
                        )
                    )
                else:
                    assert ch.reference["dept_meta"].fetchall() == []
                    out.append(ch.result(doc_id=str(ch.keys["id"]), label="none", ref_cite=ch.cite()))
            return out

        preview = b.chunks("docs", field="body", chars=5).run(
            tag_chunk_batch,
            reference={"dept_meta": "dept"},
            batch=2,
            parallel=2,
            strict=True,
        )
        assert preview.processed == 7 and not preview.failures
        assert {r["doc_id"]: r["label"] for r in preview} == {"D-1": "alpha", "D-2": "beta", "D-3": "none"}

        rel_chunks = b.chunks("docs", field="body", chars=5).run(
            tag_chunk_batch,
            into="mc_chunks",
            reference={"dept_meta": "dept"},
            batch=2,
            parallel=2,
            strict=True,
        )
        assert rel_chunks.summary.failed == 0 and rel_chunks.summary.reused == 7
        assert b.sql("SELECT DISTINCT state FROM mc_chunks_status").fetchall() == [("done",)]

        b.add_table("dept_meta", [{"id": "DM-B", "dept": "B", "label": "beta-v2"}], key="id")
        plan_chunks = b.chunks("docs", field="body", chars=5).plan(
            tag_chunk_batch,
            into="mc_chunks",
            reference={"dept_meta": "dept"},
            batch=2,
        )
        assert plan_chunks.to_run == 2 and plan_chunks.reused == 5
        rel_chunks2 = b.chunks("docs", field="body", chars=5).run(
            tag_chunk_batch,
            into="mc_chunks",
            reference={"dept_meta": "dept"},
            batch=2,
            strict=True,
        )
        assert rel_chunks2.summary.processed == 2 and rel_chunks2.summary.reused == 5
        assert dict(b.sql("SELECT DISTINCT doc_id, label FROM mc_chunks").fetchall()) == {
            "D-1": "alpha",
            "D-2": "beta-v2",
            "D-3": "none",
        }

        audio_dir = tmp_path / "audio"
        audio_dir.mkdir()
        make_wav(audio_dir / "tone.wav", seconds=2.0)
        b.add_files("audio", audio_dir)
        audio_sha = str(b.sql("SELECT sha256 FROM audio").fetchone()[0])
        b.add_table("audio_meta", [{"id": "AM-1", "sha256": audio_sha, "tag": "tone-ok"}], key="id")

        @laceleaf.tool(columns={"tag": str})
        def tag_clip(clip: laceleaf.Clip) -> dict[str, str]:
            scoped = clip.reference_rows("audio_meta")
            return {"tag": str(scoped[0]["tag"]) if scoped else "miss"}

        rel_clips = b.clips("audio", seconds=1.0).run(
            tag_clip,
            into="clips_by_sha",
            reference={"audio_meta": "sha256"},
            strict=True,
        )
        assert rel_clips.summary.processed == 2 and rel_clips.summary.failed == 0
        assert b.sql("SELECT tag FROM clips_by_sha").fetchall() == [("tone-ok",), ("tone-ok",)]

        notes_dir = tmp_path / "notes"
        notes_dir.mkdir()
        (notes_dir / "n1.txt").write_text("0123456789abcdefghij", encoding="utf-8")
        b.add_files("notes", notes_dir)
        note_sha = str(b.sql("SELECT sha256 FROM notes").fetchone()[0])
        b.add_table("note_meta", [{"id": "NM-1", "sha256": note_sha, "tag": "note-ok"}], key="id")

        @laceleaf.tool(columns={"tag": str})
        def tag_note_chunk(chunk: laceleaf.Chunk) -> dict[str, str]:
            scoped = chunk.reference_rows("note_meta")
            return {"tag": str(scoped[0]["tag"]) if scoped else "miss"}

        rel_note_chunks = b.chunks("notes", chars=10).run(
            tag_note_chunk,
            into="note_chunks_by_sha",
            reference={"note_meta": "sha256"},
            strict=True,
        )
        assert rel_note_chunks.summary.processed == 2 and rel_note_chunks.summary.failed == 0
        assert b.sql("SELECT tag FROM note_chunks_by_sha").fetchall() == [("note-ok",), ("note-ok",)]


def test_owner_key_nonexistent_column_raises_invalid_argument(tmp_path: Path) -> None:
    """Keyed reference column absent from both selection and owner raises LaceleafError('invalid_argument'), never BinderException."""
    with laceleaf.open(tmp_path / "b", create=True) as b:
        pdf_dir = tmp_path / "pdfs"
        pdf_dir.mkdir()
        make_pdf(pdf_dir / "doc.pdf", ["Page 1"])
        b.add_files("files", pdf_dir)
        b.add_table("docs", [{"id": "D-1", "dept": "A", "body": "hello world"}], key="id")
        b.add_table("meta", [{"id": "M-1", "sha256": "x", "dept": "A"}], key="id")
        b.save_view("empty_docs", "SELECT unit_ref FROM docs WHERE false")

        @laceleaf.tool(columns={"ok": bool})
        def noop(unit: Any) -> dict[str, bool]:
            return {"ok": True}

        # Page selection: missing left key on both selection and owner -> invalid_argument (saved + preview).
        with pytest.raises(laceleaf.LaceleafError) as exc_page:
            b.pages("files").run(noop, into="bad_page", reference={"meta": ("no_such_col", "sha256")}, strict=True)
        assert exc_page.value.code == "invalid_argument"
        assert "no_such_col" in str(exc_page.value)

        with pytest.raises(laceleaf.LaceleafError) as exc_page_preview:
            b.pages("files").run(noop, reference={"meta": ("no_such_col", "sha256")}, strict=True)
        assert exc_page_preview.value.code == "invalid_argument"

        # Chunk selection: missing left key on both selection and owner -> invalid_argument.
        with pytest.raises(laceleaf.LaceleafError) as exc_chunk:
            b.chunks("docs", field="body", chars=5).run(
                noop, into="bad_chunk", reference={"meta": ("no_such_col", "dept")}, strict=True
            )
        assert exc_chunk.value.code == "invalid_argument"
        assert "no_such_col" in str(exc_chunk.value)

        # Empty selection / empty view: valid owner key succeeds; missing key raises invalid_argument.
        res_empty_ok = b["empty_docs"].run(noop, reference={"meta": "dept"}, strict=True)
        assert res_empty_ok.processed == 0

        with pytest.raises(laceleaf.LaceleafError) as exc_empty_bad:
            b["empty_docs"].run(noop, reference={"meta": ("no_such_col", "dept")}, strict=True)
        assert exc_empty_bad.value.code == "invalid_argument"

        with pytest.raises(laceleaf.LaceleafError) as exc_sql_empty:
            b.sql("SELECT unit_ref FROM docs WHERE false").run(
                noop, reference={"meta": ("no_such_col", "dept")}, strict=True
            )
        assert exc_sql_empty.value.code == "invalid_argument"

        # Missing right key on reference relation -> invalid_argument.
        with pytest.raises(laceleaf.LaceleafError) as exc_right:
            b.pages("files").run(noop, reference={"meta": ("sha256", "no_such_right")}, strict=True)
        assert exc_right.value.code == "invalid_argument"


def test_keyed_reference_view_order_and_arrow_value_shapes_parity(tmp_path: Path) -> None:
    """Codex #11209/#11210: saved view ORDER BY and Arrow value shapes match across bound, unkeyed, and fallback lookups."""
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("src", [{"id": 1, "vendor": "x"}, {"id": 2, "vendor": "x"}], key="id")
        b.add_table("items", [{"id": i, "vendor": "x"} for i in range(1, 5)], key="id")
        b.save_view(
            "ranked",
            "SELECT *, "
            "MAP(['amount'], [id]) AS m, "
            "CAST('00000000-0000-0000-0000-00000000000' || CAST(id AS VARCHAR) AS UUID) AS u, "
            "{'rank': id, 'tag': 'item-' || CAST(id AS VARCHAR)} AS st, "
            "[id, id * 10] AS lst, "
            "CAST(id * 1.25 AS DECIMAL(10, 2)) AS dec, "
            "DATE '2025-01-01' + CAST(id AS INTEGER) AS dt, "
            "TIMESTAMP '2025-01-01 12:00:00' + to_seconds(id) AS ts, "
            "'\\x01\\x02'::BLOB AS raw_bytes, "
            "id + 100 AS _laceleaf_ord, "
            "id + 200 AS _LACELEAF_SRC_REF "
            "FROM items ORDER BY id DESC",
        )

        def _assert_ranked_parity(
            found: list[laceleaf.Row],
            via_rel: list[dict[str, Any]],
            via_arrow: list[dict[str, Any]],
        ) -> dict[str, str]:
            assert [r["id"] for r in found] == [4, 3, 2, 1]
            assert [r["id"] for r in via_rel] == [4, 3, 2, 1]
            assert [r["id"] for r in via_arrow] == [4, 3, 2, 1]
            top, arrow_top = found[0], via_arrow[0]
            assert top["m"] == [("amount", 4)] and type(top["m"]) is type(arrow_top["m"])
            assert top["u"] == "00000000-0000-0000-0000-000000000004" and isinstance(top["u"], str)
            assert type(top["u"]) is type(arrow_top["u"])
            assert top["st"] == {"rank": 4, "tag": "item-4"} and top["st"] == arrow_top["st"]
            assert top["lst"] == [4, 40] and top["lst"] == arrow_top["lst"]
            assert top["dec"] == Decimal("5.00") and isinstance(top["dec"], Decimal)
            assert top["dt"] == arrow_top["dt"] and type(top["dt"]) is type(arrow_top["dt"])
            assert top["ts"] == arrow_top["ts"] and type(top["ts"]) is type(arrow_top["ts"])
            assert top["raw_bytes"] == arrow_top["raw_bytes"] and isinstance(top["raw_bytes"], bytes)
            assert top["_laceleaf_ord"] == 104 and top["_LACELEAF_SRC_REF"] == 204
            return {
                "via_rows": ",".join(str(r["id"]) for r in found),
                "via_rel": ",".join(str(r["id"]) for r in via_rel),
                "shape": repr(top["m"]),
            }

        @laceleaf.tool(columns={"via_rows": str, "via_rel": str, "shape": str})
        def read_ranked(row: laceleaf.Row) -> dict[str, str]:
            found = row.reference_rows("ranked")
            via_rel = row.reference["ranked"].rows()
            via_arrow = row.reference["ranked"].to_arrow_table().to_pylist()
            direct = row.reference_row("ranked", found[0].ref)
            assert direct["m"] == found[0]["m"] and direct["u"] == found[0]["u"]
            return _assert_ranked_parity(found, via_rel, via_arrow)

        # 1. Bound keyed saved run + rerun cache hit (exercises digest() over Arrow-shaped sides).
        rel_keyed = b["src"].run(read_ranked, into="out_keyed", reference={"ranked": "vendor"}, strict=True)
        assert rel_keyed.summary.processed == 2 and rel_keyed.summary.failed == 0
        expected_rows = [("4,3,2,1", "4,3,2,1", "[('amount', 4)]")] * 2
        assert b.sql("SELECT via_rows, via_rel, shape FROM out_keyed").fetchall() == expected_rows

        rel_rerun = b["src"].run(read_ranked, into="out_keyed", reference={"ranked": "vendor"}, strict=True)
        assert rel_rerun.summary.processed == 0 and rel_rerun.summary.reused == 2 and rel_rerun.summary.failed == 0

        # 2. Unkeyed saved run parity.
        rel_unkeyed = b["src"].run(read_ranked, into="out_unkeyed", reference="ranked", strict=True)
        assert rel_unkeyed.summary.processed == 2 and rel_unkeyed.summary.failed == 0
        assert b.sql("SELECT via_rows, via_rel, shape FROM out_unkeyed").fetchall() == expected_rows

        # 3. Fallback `Relation.row(...)` lookup parity (both keyed and unkeyed).
        src_ref = str(b["src"].order("id").project("unit_ref").fetchone()[0])
        expected_rel = b["ranked"].rows()
        expected_arrow = b["ranked"].to_arrow_table().to_pylist()
        held_keyed = b["src"].row(src_ref, reference={"ranked": "vendor"})
        assert held_keyed is not None
        _assert_ranked_parity(held_keyed.reference_rows("ranked"), expected_rel, expected_arrow)

        held_unkeyed = b["src"].row(src_ref, reference="ranked")
        assert held_unkeyed is not None
        _assert_ranked_parity(held_unkeyed.reference_rows("ranked"), expected_rel, expected_arrow)


def test_dotted_relation_keyed_reference_preserves_insertion_order(tmp_path: Path) -> None:
    """Dotted relation names (e.g. `p.contracts`) preserve insertion order C-00..C-11 matching `.reference[...].rows()`."""
    with laceleaf.open(tmp_path / "b", create=True) as b:
        expected_ids = [f"C-{i:02d}" for i in range(12)]
        b.add_table("src", [{"id": "S-1", "dept": "D-1"}], key="id")
        b.add_table(
            "p.contracts",
            [{"id": cid, "dept": "D-1", "seq": i} for i, cid in enumerate(expected_ids)],
            key="id",
        )

        @laceleaf.tool(columns={"via_rows": str, "via_rel": str})
        def read_dotted(row: laceleaf.Row) -> dict[str, str]:
            via_rows = [str(r["id"]) for r in row.reference_rows("p.contracts")]
            via_rel = [str(r["id"]) for r in row.reference["p.contracts"].rows()]
            assert via_rows == expected_ids
            assert via_rel == expected_ids
            return {"via_rows": ",".join(via_rows), "via_rel": ",".join(via_rel)}

        rel = b["src"].run(read_dotted, into="out_dotted", reference={"p.contracts": "dept"}, strict=True)
        assert rel.summary.processed == 1 and rel.summary.failed == 0
        expected_csv = ",".join(expected_ids)
        assert b.sql("SELECT via_rows, via_rel FROM out_dotted").fetchall() == [(expected_csv, expected_csv)]

        src_ref = str(b["src"].project("unit_ref").fetchone()[0])
        held = b["src"].row(src_ref, reference={"p.contracts": "dept"})
        assert held is not None
        assert [str(r["id"]) for r in held.reference_rows("p.contracts")] == expected_ids
