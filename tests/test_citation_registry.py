"""Saving citations looks up only the incoming refs in the registry, never the whole registry, and writes each once."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

import laceleaf
from laceleaf import citations
from laceleaf.citations import CITATION_REGISTRY_NAME, REGISTRY_SCHEMA
from laceleaf.errors import LaceleafError
from laceleaf.storage.catalog import RelationDescriptor
from laceleaf.storage.row_types import _ROW_DELETED, _ROW_HASH, _ROW_SEQ, _row_hash, _rows_to_arrow


def test_citation_registry_upsert_skips_full_key_state_scan_and_deduplicates_across_flushes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Running a citing tool over >256 units (multiple 128-unit flushes) never calls `core._current_key_state`
    on `_laceleaf_citations` and deduplicates repeated citations identically across flushes."""
    root = tmp_path / "cite_flush_bucket"
    with laceleaf.open(root, create=True) as b:
        b.add_table(
            "docs",
            [{"id": i, "body": f"clause {i:04d} shared_token"} for i in range(300)],
            key="id",
        )

        orig_key_state = b.core._current_key_state

        def forbid_citation_full_scan(desc: RelationDescriptor) -> dict[tuple[Any, ...], tuple[str, str]]:
            if desc.name == CITATION_REGISTRY_NAME:
                raise AssertionError("_upsert_registry_in_tx must not call core._current_key_state on _laceleaf_citations")
            return orig_key_state(desc)

        monkeypatch.setattr(b.core, "_current_key_state", forbid_citation_full_scan)

        @laceleaf.tool(columns={"extracted": str})
        def extract(row: laceleaf.Row) -> dict[str, Any]:
            return {
                "extracted": f"e{row['id']}",
                "cite": [
                    row.cite(f"clause {row['id']:04d}", field="body"),
                    row.cite("shared_token", field="body"),
                ],
            }

        out = b["docs"].run(extract, into="claims", strict=True)
        assert out.summary.processed == 300
        assert out.summary.failed == 0

        # Re-running with reuse=False re-emits the exact same citations across multiple flushes
        # and must skip re-writing unchanged registry rows without calling `_current_key_state`.
        with b.core.catalog.read() as rev_before:
            parts_before = rev_before.relations[CITATION_REGISTRY_NAME].parts

        out2 = b["docs"].run(extract, into="claims_copy", strict=True)
        assert out2.summary.processed == 300

        with b.core.catalog.read() as rev_after:
            parts_after = rev_after.relations[CITATION_REGISTRY_NAME].parts
        assert parts_after == parts_before

        # Verify all 600 unique citations resolve identically on warm and cold opens.
        warm_rows = b["claims"].rows()
        assert len(warm_rows) == 300
        assert all(len(r["cite"]) == 2 for r in warm_rows)
        assert warm_rows[0]["cite"][0].quote.startswith("clause ")
        assert warm_rows[0]["cite"][1].quote == "shared_token"

    with laceleaf.open(root) as cold:
        cold_rows = cold["claims"].rows()
        assert len(cold_rows) == 300
        assert {(r["extracted"], tuple(c.ref for c in r["cite"])) for r in cold_rows} == {
            (r["extracted"], tuple(c.ref for c in r["cite"])) for r in warm_rows
        }


def test_citation_registry_upsert_edge_cases_dedup_update_conflict_deleted_and_large_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`_upsert_registry_in_tx` handles first flush, in-batch duplicates, unchanged skips, source-only updates,
    non-source conflicts, soft-deleted keys, and large batches (5,000 refs) without `_current_key_state`."""
    root = tmp_path / "cite_edges"
    with laceleaf.open(root, create=True) as b:
        b.add_table("docs", [{"id": 1, "body": "alpha beta gamma"}], key="id")
        u_row = b.sql("SELECT unit_ref FROM docs WHERE id = 1").fetchone()
        assert u_row is not None
        uref = str(u_row[0])

        orig_key_state = b.core._current_key_state

        def forbid_citation_full_scan(desc: RelationDescriptor) -> dict[tuple[Any, ...], tuple[str, str]]:
            if desc.name == CITATION_REGISTRY_NAME:
                raise AssertionError("unexpected _current_key_state scan on _laceleaf_citations")
            return orig_key_state(desc)

        monkeypatch.setattr(b.core, "_current_key_state", forbid_citation_full_scan)

        c_alpha = b.cite(uref, "alpha", field="body")
        c_beta = b.cite(uref, "beta", field="body")
        rec_alpha = citations._citation_to_record(c_alpha)
        rec_beta = citations._citation_to_record(c_beta)

        # 1. First flush (registry does not exist yet) with duplicate `cite` in the same batch.
        with b.core.catalog.write() as tx:
            citations._upsert_registry_in_tx(b.core, tx, [rec_alpha, rec_alpha, rec_beta])
        with b.core.catalog.read() as rev1:
            parts1 = rev1.relations[CITATION_REGISTRY_NAME].parts
            assert len(parts1) == 1

        # 2. Re-upserting identical records is a strict no-op (no new Parquet part written).
        with b.core.catalog.write() as tx:
            citations._upsert_registry_in_tx(b.core, tx, [rec_alpha, rec_beta])
        with b.core.catalog.read() as rev2:
            assert rev2.relations[CITATION_REGISTRY_NAME].parts == parts1

        # 3. Source-only update succeeds; non-source conflict raises `citation_mismatch`.
        renamed_alpha = {**rec_alpha, "source": "moved/doc.txt"}
        with b.core.catalog.write() as tx:
            citations._upsert_registry_in_tx(b.core, tx, [renamed_alpha])
        assert b.sql(
            f"SELECT source FROM {CITATION_REGISTRY_NAME} WHERE cite = ?",
            params=[c_alpha.ref],
        ).fetchone() == ("moved/doc.txt",)

        bad_alpha = {**rec_alpha, "quote": "tampered"}
        with pytest.raises(LaceleafError) as exc:
            with b.core.catalog.write() as tx:
                citations._upsert_registry_in_tx(b.core, tx, [bad_alpha])
        assert exc.value.code == "citation_mismatch"

        # 4. Soft-deleted registry row is treated as absent (re-inserting succeeds even with updated payload).
        user_cols = [c for c, _ in REGISTRY_SCHEMA]
        with b.core.catalog.write() as tx:
            existing = tx.relations[CITATION_REGISTRY_NAME]
            tomb_seq = next(iter(tx.allocate_ids(f"part_seq:{CITATION_REGISTRY_NAME}", 1)))
            tomb_id = next(iter(tx.allocate_ids(f"row:{CITATION_REGISTRY_NAME}", 1)))
            tomb_rec = {c: rec_beta.get(c) for c in user_cols}
            tomb_row = {
                "unit_ref": f"{CITATION_REGISTRY_NAME}:{tomb_id}.0",
                **tomb_rec,
                _ROW_HASH: _row_hash(tomb_rec, user_cols),
                _ROW_SEQ: tomb_seq,
                _ROW_DELETED: True,
            }
            specs = [
                ("unit_ref", "VARCHAR"),
                *REGISTRY_SCHEMA,
                (_ROW_HASH, "VARCHAR"),
                (_ROW_SEQ, "BIGINT"),
                (_ROW_DELETED, "BOOLEAN"),
            ]
            promoted = b.core._stage_and_promote(
                CITATION_REGISTRY_NAME, _rows_to_arrow(CITATION_REGISTRY_NAME, [tomb_row], specs)
            )
            tx.set_relation(
                RelationDescriptor(
                    name=CITATION_REGISTRY_NAME,
                    schema=REGISTRY_SCHEMA,
                    policy="keyed",
                    parts=(*existing.parts, promoted),
                    keys=("cite",),
                )
            )

        reborn_beta = {**rec_beta, "quote": "beta_reborn"}
        with b.core.catalog.write() as tx:
            citations._upsert_registry_in_tx(b.core, tx, [reborn_beta])
        assert b.sql(
            f"SELECT quote FROM {CITATION_REGISTRY_NAME} WHERE cite = ?",
            params=[c_beta.ref],
        ).fetchone() == ("beta_reborn",)

        # 5. Large batch (5,000 refs) works without hitting SQL placeholder limits and deduplicates on re-upsert.
        large_recs = [
            {
                **rec_alpha,
                "cite": f"{uref}#bulk_{i:05d}",
                "quote": f"bulk quote {i:05d}",
            }
            for i in range(5000)
        ]
        with b.core.catalog.write() as tx:
            citations._upsert_registry_in_tx(b.core, tx, large_recs)
        assert b.sql(f"SELECT count(*) FROM {CITATION_REGISTRY_NAME}").fetchone() == (5002,)

        with b.core.catalog.read() as rev_large:
            parts_large = rev_large.relations[CITATION_REGISTRY_NAME].parts
        # Re-upserting all 5,000 unchanged records writes 0 new parts.
        with b.core.catalog.write() as tx:
            citations._upsert_registry_in_tx(b.core, tx, large_recs)
        with b.core.catalog.read() as rev_large_2:
            assert rev_large_2.relations[CITATION_REGISTRY_NAME].parts == parts_large
