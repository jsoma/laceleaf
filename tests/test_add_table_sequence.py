"""add_table(sequence=...): laceleaf numbers a key column itself, under its own writer lock."""
import multiprocessing
from pathlib import Path

import pyarrow as pa
import pytest

import laceleaf
from laceleaf import LaceleafError


def _append_decisions(args: tuple[str, int]) -> list[int]:
    """One writer process: 25 single-row appends, each numbered by laceleaf. Returns the IDs it was given."""
    path, worker = args
    got: list[int] = []
    with laceleaf.open(path, lock_timeout=120) as b:
        for n in range(25):
            rel = b.add_table(
                "decisions",
                [{"worker": worker, "n": n, "verdict": "keep"}],
                key="decision_id",
                mode="append",
                sequence="decision_id",
            )
            got.extend(rel.summary.assigned_ids)
    return got


def test_four_processes_get_distinct_ids_1_to_100(tmp_path: Path) -> None:
    path = tmp_path / "bucket"
    laceleaf.open(path, create=True).close()
    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(4) as pool:
        per_worker = pool.map(_append_decisions, [(str(path), w) for w in range(4)])
    assigned = sorted(i for ids in per_worker for i in ids)
    assert assigned == list(range(1, 101))
    with laceleaf.open(path) as b:
        rows = b.sql("SELECT decision_id, worker, n FROM decisions ORDER BY decision_id").fetchall()
    assert [r[0] for r in rows] == list(range(1, 101))
    assert len({(r[1], r[2]) for r in rows}) == 100


def test_deleted_highest_id_is_not_reused_across_reopen(tmp_path: Path) -> None:
    path = tmp_path / "bucket"
    with laceleaf.open(path, create=True) as b:
        rows = [{"verdict": f"v{i}"} for i in range(100)]
        b.add_table("decisions", rows, key="decision_id", sequence="decision_id")
        b.delete_rows("decisions", 100)
        rel = b.add_table("decisions", [{"verdict": "after"}], key="decision_id", sequence="decision_id")
        assert list(rel.summary.assigned_ids) == [101]
        b.delete_rows("decisions", 101)
    with laceleaf.open(path) as b:
        rel = b.add_table("decisions", [{"verdict": "reopened"}], key="decision_id", sequence="decision_id")
        assert list(rel.summary.assigned_ids) == [102]
        assert b.sql("SELECT max(decision_id), count(*) FROM decisions").fetchone() == (102, 100)


def test_summary_reports_assigned_ids(tmp_path: Path) -> None:
    with laceleaf.open(tmp_path / "bucket", create=True) as b:
        first = b.add_table(
            "decisions",
            [{"verdict": "a"}, {"verdict": "b"}, {"verdict": "c", "decision_id": None}],
            key="decision_id",
            sequence="decision_id",
        ).summary
        assert list(first.assigned_ids) == [1, 2, 3]
        assert first.added == 3
        second = b.add_table(
            "decisions", [{"verdict": "d"}, {"verdict": "e"}], key="decision_id", sequence="decision_id"
        ).summary
        assert list(second.assigned_ids) == [4, 5]
        assert sorted(b.sql("SELECT decision_id FROM decisions").fetchall()) == [(i,) for i in range(1, 6)]


def test_table_made_without_sequence_continues_from_max(tmp_path: Path) -> None:
    with laceleaf.open(tmp_path / "bucket", create=True) as b:
        b.add_table("decisions", [{"decision_id": 3, "verdict": "a"}, {"decision_id": 7, "verdict": "b"}], key="decision_id")
        rel = b.add_table("decisions", [{"verdict": "c"}], key="decision_id", sequence="decision_id")
        assert list(rel.summary.assigned_ids) == [8]


def test_row_that_gives_a_sequence_value_is_refused(tmp_path: Path) -> None:
    with laceleaf.open(tmp_path / "bucket", create=True) as b:
        b.add_table("decisions", [{"verdict": "a"}], key="decision_id", sequence="decision_id")
        with pytest.raises(LaceleafError, match="decision_id") as info:
            b.add_table(
                "decisions",
                [{"verdict": "b"}, {"decision_id": 1, "verdict": "overwrite"}],
                key="decision_id",
                sequence="decision_id",
            )
        assert info.value.code == "invalid_argument"
        assert b.sql("SELECT decision_id, verdict FROM decisions").fetchall() == [(1, "a")]


def test_sequence_with_replace_mode_is_refused(tmp_path: Path) -> None:
    with laceleaf.open(tmp_path / "bucket", create=True) as b:
        with pytest.raises(LaceleafError, match="append") as info:
            b.add_table("decisions", [{"verdict": "a"}], key="decision_id", mode="replace", sequence="decision_id")
        assert info.value.code == "invalid_argument"


def test_sequence_column_outside_the_key_is_refused(tmp_path: Path) -> None:
    with laceleaf.open(tmp_path / "bucket", create=True) as b:
        with pytest.raises(LaceleafError, match="key") as info:
            b.add_table("decisions", [{"slug": "x"}], key="slug", sequence="decision_id")
        assert info.value.code == "invalid_argument"


def test_declared_text_type_for_the_sequence_column_is_refused_and_makes_no_table(tmp_path: Path) -> None:
    with laceleaf.open(tmp_path / "bucket", create=True) as b:
        with pytest.raises(LaceleafError, match="integer") as info:
            b.add_table(
                "decisions", [{"verdict": "a"}], key="decision_id", sequence="decision_id", types={"decision_id": str}
            )
        assert info.value.code == "type_mismatch"
        assert "decisions" not in b.names()


def test_declared_text_type_on_empty_input_is_refused(tmp_path: Path) -> None:
    with laceleaf.open(tmp_path / "bucket", create=True) as b:
        with pytest.raises(LaceleafError, match="integer") as info:
            b.add_table(
                "decisions",
                [],
                key="decision_id",
                sequence="decision_id",
                types={"decision_id": str, "verdict": str},
            )
        assert info.value.code == "type_mismatch"
        assert "decisions" not in b.names()


def test_integer_declared_or_arrow_type_accepts_a_second_sequenced_append(tmp_path: Path) -> None:
    with laceleaf.open(tmp_path / "bucket", create=True) as b:
        first = b.add_table(
            "declared", [{"verdict": "a"}], key="decision_id", sequence="decision_id", types={"decision_id": int}
        ).summary
        second = b.add_table("declared", [{"verdict": "b"}], key="decision_id", sequence="decision_id").summary
        assert (list(first.assigned_ids), list(second.assigned_ids)) == ([1], [2])

        rows = pa.table({"decision_id": pa.array([None, None], pa.int32()), "verdict": ["a", "b"]})
        first = b.add_table("arrow", rows, key="decision_id", sequence="decision_id").summary
        second = b.add_table("arrow", rows, key="decision_id", sequence="decision_id").summary
        assert (list(first.assigned_ids), list(second.assigned_ids)) == ([1, 2], [3, 4])
