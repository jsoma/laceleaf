"""Keyed references (`reference={"tbl": "file"}` / `("left", "right")`) over `files` collections."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow as pa
import pytest
from conftest import make_pdf
from pr3_fakes import counts, in_new_process

import laceleaf
from laceleaf.errors import LaceleafError

CALLS: Counter[str] = Counter()


@laceleaf.tool(columns={"label": str})
def apply_override(file: laceleaf.File) -> dict[str, Any]:
    CALLS["apply_override"] += 1
    rows = file.reference_rows("overrides")
    rel_labels = [str(r[0]) for r in file.reference["overrides"].project("label").fetchall()]
    if rel_labels != [str(r["label"]) for r in rows]:
        raise ValueError(f"relation/row mismatch: {rel_labels!r}")
    if not rows:
        return {"label": f"default:{file.file}"}
    return {"label": ",".join(sorted(str(r["label"]) for r in rows))}


@laceleaf.tool(columns={"label": str})
def apply_page_override(page: laceleaf.Page) -> dict[str, Any]:
    CALLS["apply_page_override"] += 1
    rows = page.reference_rows("overrides")
    if not rows:
        return {"label": f"p{page.number}:none"}
    return {"label": f"p{page.number}:{','.join(sorted(str(r['label']) for r in rows))}"}


def _add_text_files(b: laceleaf.Bucket, root: Path, names: list[str]) -> list[str]:
    paths: list[str] = []
    for name in names:
        p = root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(f"body of {name}", encoding="utf-8")
        paths.append(str(p))
    b.add_files("files", paths)
    return sorted(str(r[0]) for r in b.sql("SELECT file FROM files ORDER BY file").fetchall())


def test_run_keyed_reference_over_files_selective_invalidation(b: laceleaf.Bucket, tmp_path: Path) -> None:
    CALLS.clear()
    f_a, f_b, f_c = _add_text_files(b, tmp_path, ["a.txt", "b.txt", "c.txt"])
    b.add_table(
        "overrides",
        [
            {"id": "O1", "file": f_a, "label": "alpha"},
            {"id": "O2", "file": f_b, "label": "beta"},
        ],
        key="id",
    )

    rel1 = b.run(apply_override, over="files", reference={"overrides": "file"}, into="tagged", strict=True)
    assert (rel1.summary.processed, rel1.summary.reused) == (3, 0)
    assert CALLS["apply_override"] == 3
    assert dict(b.sql("SELECT file, label FROM tagged").fetchall()) == {
        f_a: "alpha",
        f_b: "beta",
        f_c: f"default:{f_c}",
    }

    # Unchanged re-plan reuses all 3 files.
    p_clean = b.plan(apply_override, over="files", reference={"overrides": "file"}, into="tagged")
    assert (p_clean.to_run, p_clean.reused, p_clean.rerun) == (0, 3, {})

    # Edit 1 row in overrides -> only that 1 matching file reruns with reason `reference changed`.
    b.add_table("overrides", [{"id": "O1", "file": f_a, "label": "alpha-v2"}], key="id", mode="append")
    p_edit = b.plan(apply_override, over="files", reference={"overrides": "file"}, into="tagged")
    assert (p_edit.to_run, p_edit.reused, p_edit.rerun) == (1, 2, {"reference changed": 1})
    assert "1 rerun (reference changed)" in counts(p_edit)

    status_states = [str(st) for st, in b.sql("SELECT state FROM tagged_status").fetchall()]
    assert status_states.count("out_of_date") == 1
    assert status_states.count("done") == 2

    rel2 = b.run(apply_override, over="files", reference={"overrides": "file"}, into="tagged", strict=True)
    assert (rel2.summary.processed, rel2.summary.reused) == (1, 2)
    assert CALLS["apply_override"] == 4
    assert dict(b.sql("SELECT file, label FROM tagged").fetchall()) == {
        f_a: "alpha-v2",
        f_b: "beta",
        f_c: f"default:{f_c}",
    }

    # 0 -> 1: adding a matching row for c.txt reruns ONLY c.txt.
    b.add_table("overrides", [{"id": "O3", "file": f_c, "label": "gamma"}], key="id", mode="append")
    p_add = b.plan(apply_override, over="files", reference={"overrides": "file"}, into="tagged")
    assert (p_add.to_run, p_add.reused, p_add.rerun) == (1, 2, {"reference changed": 1})

    rel3 = b.run(apply_override, over="files", reference={"overrides": "file"}, into="tagged", strict=True)
    assert (rel3.summary.processed, rel3.summary.reused) == (1, 2)
    assert CALLS["apply_override"] == 5
    assert dict(b.sql("SELECT file, label FROM tagged").fetchall()) == {
        f_a: "alpha-v2",
        f_b: "beta",
        f_c: "gamma",
    }

    # 1 -> 0: deleting O2 reruns ONLY b.txt.
    b.delete_rows("overrides", "O2")
    p_del = b.plan(apply_override, over="files", reference={"overrides": "file"}, into="tagged")
    assert (p_del.to_run, p_del.reused, p_del.rerun) == (1, 2, {"reference changed": 1})
    rel4 = b.run(apply_override, over="files", reference={"overrides": "file"}, into="tagged", strict=True)
    assert (rel4.summary.processed, rel4.summary.reused) == (1, 2)
    assert dict(b.sql("SELECT file, label FROM tagged").fetchall()) == {
        f_a: "alpha-v2",
        f_b: f"default:{f_b}",
        f_c: "gamma",
    }


def test_define_and_refresh_keyed_reference_over_files(b: laceleaf.Bucket, tmp_path: Path) -> None:
    CALLS.clear()
    f_a, f_b, f_c = _add_text_files(b, tmp_path, ["a.txt", "b.txt", "c.txt"])
    b.add_table(
        "overrides",
        [{"id": "O1", "file": f_a, "label": "one"}],
        key="id",
    )

    b.define("tagged", apply_override, over="files", reference={"overrides": "file"})
    assert counts(b.plan()) == "tagged: 3 to run"
    b.refresh()
    assert CALLS["apply_override"] == 3
    assert dict(b.sql("SELECT file, label FROM tagged").fetchall()) == {
        f_a: "one",
        f_b: f"default:{f_b}",
        f_c: f"default:{f_c}",
    }
    assert counts(b.plan()) == "tagged: 3 reused"

    # Edit row for a.txt -> only a.txt reruns.
    b.add_table("overrides", [{"id": "O1", "file": f_a, "label": "one-edited"}], key="id", mode="append")
    assert counts(b.plan()) == "tagged: 1 to run, 1 rerun (reference changed), 2 reused"
    b.refresh()
    assert CALLS["apply_override"] == 4
    assert dict(b.sql("SELECT file, label FROM tagged").fetchall()) == {
        f_a: "one-edited",
        f_b: f"default:{f_b}",
        f_c: f"default:{f_c}",
    }

    # Add row for previously unmatched b.txt -> only b.txt reruns.
    b.add_table("overrides", [{"id": "O2", "file": f_b, "label": "two"}], key="id", mode="append")
    assert counts(b.plan()) == "tagged: 1 to run, 1 rerun (reference changed), 2 reused"
    b.refresh()
    assert CALLS["apply_override"] == 5
    assert dict(b.sql("SELECT file, label FROM tagged").fetchall()) == {
        f_a: "one-edited",
        f_b: "two",
        f_c: f"default:{f_c}",
    }


def test_keyed_reference_over_files_tuple_columns_and_non_file_column(b: laceleaf.Bucket, tmp_path: Path) -> None:
    CALLS.clear()
    f_a, f_b = _add_text_files(b, tmp_path, ["a.txt", "b.txt"])
    b.add_table(
        "overrides",
        [
            {"id": "O1", "doc_file": f_a, "label": "from-tuple"},
            {"id": "O2", "doc_file": f_b, "label": "other"},
        ],
        key="id",
    )

    rel = b.run(
        apply_override,
        over="files",
        reference={"overrides": ("file", "doc_file")},
        into="by_tuple",
        strict=True,
    )
    assert (rel.summary.processed, rel.summary.reused) == (2, 0)
    assert dict(b.sql("SELECT file, label FROM by_tuple").fetchall()) == {
        f_a: "from-tuple",
        f_b: "other",
    }

    # Scoping enforces that a file cannot fetch another file's reference row via reference_row().
    other_ref = str(b.sql("SELECT unit_ref FROM overrides WHERE id = 'O2'").fetchone()[0])

    @laceleaf.tool(columns={"x": str})
    def peek_other(file: laceleaf.File) -> dict[str, Any]:
        if file.file == f_a:
            file.reference_row("overrides", other_ref)
        return {"x": "ok"}

    with pytest.raises(LaceleafError) as exc_scope:
        b.run(peek_other, over="files", reference={"overrides": ("file", "doc_file")}, into="scoped_err", strict=True)
    assert exc_scope.value.code == "unknown_ref"

    # Keying on another column of `files` (e.g., sha256) also works and invalidates selectively.
    sha_by_file = dict(b.sql("SELECT file, sha256 FROM files").fetchall())
    b.add_table(
        "sha_notes",
        [{"id": "S1", "doc_sha": sha_by_file[f_a], "note": "known-hash"}],
        key="id",
    )

    @laceleaf.tool(columns={"note": str})
    def read_sha_note(file: laceleaf.File) -> dict[str, Any]:
        rows = file.reference_rows("sha_notes")
        return {"note": str(rows[0]["note"]) if rows else "none"}

    rel_sha = b.run(
        read_sha_note,
        over="files",
        reference={"sha_notes": ("sha256", "doc_sha")},
        into="by_sha",
        strict=True,
    )
    assert (rel_sha.summary.processed, rel_sha.summary.reused) == (2, 0)
    assert dict(b.sql("SELECT file, note FROM by_sha").fetchall()) == {f_a: "known-hash", f_b: "none"}

    b.add_table("sha_notes", [{"id": "S1", "doc_sha": sha_by_file[f_a], "note": "updated-hash"}], key="id", mode="append")
    p_sha = b.plan(read_sha_note, over="files", reference={"sha_notes": ("sha256", "doc_sha")}, into="by_sha")
    assert (p_sha.to_run, p_sha.reused, p_sha.rerun) == (1, 1, {"reference changed": 1})


def test_keyed_reference_over_files_invalid_columns_rejected(b: laceleaf.Bucket, tmp_path: Path) -> None:
    f_a, _ = _add_text_files(b, tmp_path, ["a.txt", "b.txt"])
    b.add_table("overrides", [{"id": "O1", "file": f_a, "label": "ok"}], key="id")

    with pytest.raises(LaceleafError) as exc_left:
        b.run(apply_override, over="files", reference={"overrides": ("no_such_col", "file")}, into="bad_left")
    assert exc_left.value.code == "invalid_argument"
    assert "no_such_col" in str(exc_left.value)

    with pytest.raises(LaceleafError) as exc_right:
        b.run(apply_override, over="files", reference={"overrides": ("file", "no_such_ref_col")}, into="bad_right")
    assert exc_right.value.code == "invalid_argument"
    assert "no_such_ref_col" in str(exc_right.value)


def test_keyed_reference_over_pages_of_files(b: laceleaf.Bucket, tmp_path: Path) -> None:
    CALLS.clear()
    pdf_a = make_pdf(tmp_path / "a.pdf", ["A page 1", "A page 2"])
    pdf_b = make_pdf(tmp_path / "b.pdf", ["B page 1"])
    b.add_files("files", [str(pdf_a), str(pdf_b)])
    f_a, f_b = sorted(str(r[0]) for r in b.sql("SELECT file FROM files ORDER BY file").fetchall())
    b.add_table("overrides", [{"id": "O1", "file": f_a, "label": "priority"}], key="id")

    rel1 = b.pages("files").run(apply_page_override, reference={"overrides": "file"}, into="page_tags", strict=True)
    assert (rel1.summary.processed, rel1.summary.reused) == (3, 0)
    assert sorted(b.sql("SELECT file, page, label FROM page_tags").fetchall()) == [
        (f_a, 1, "p1:priority"),
        (f_a, 2, "p2:priority"),
        (f_b, 1, "p1:none"),
    ]

    # Edit b.pdf override -> only b.pdf's 1 page reruns; a.pdf's 2 pages are reused.
    b.add_table("overrides", [{"id": "O2", "file": f_b, "label": "flagged"}], key="id", mode="append")
    p_page = b.pages("files").plan(apply_page_override, reference={"overrides": "file"}, into="page_tags")
    assert (p_page.to_run, p_page.reused, p_page.rerun) == (1, 2, {"reference changed": 1})
    rel2 = b.pages("files").run(apply_page_override, reference={"overrides": "file"}, into="page_tags", strict=True)
    assert (rel2.summary.processed, rel2.summary.reused) == (1, 2)
    assert sorted(b.sql("SELECT file, page, label FROM page_tags").fetchall()) == [
        (f_a, 1, "p1:priority"),
        (f_a, 2, "p2:priority"),
        (f_b, 1, "p1:flagged"),
    ]


def test_project_files_scope_keyed_reference_reopen_in_new_process(b: laceleaf.Bucket, tmp_path: Path) -> None:
    CALLS.clear()
    f_a, f_b, f_c = _add_text_files(b, tmp_path, ["scope_a/doc1.txt", "scope_a/doc2.txt", "scope_b/doc3.txt"])
    b.add_table(
        "overrides",
        [
            {"id": "O1", "file": f_a, "label": "v1-a"},
            {"id": "O2", "file": f_b, "label": "v1-b"},
            {"id": "O3", "file": f_c, "label": "v1-c"},
        ],
        key="id",
    )

    p = b.project("alice", files="SELECT file FROM files WHERE file LIKE '%scope_a/%'")
    p.define("tagged", apply_override, over="files", reference={"overrides": "file"})
    p.refresh()
    assert dict(b.sql("SELECT file, label FROM alice.tagged").fetchall()) == {
        f_a: "v1-a",
        f_b: "v1-b",
    }
    assert counts(p.plan()) == "alice.tagged: 2 reused"

    bucket_path = str(b.path)
    b.close()

    out = in_new_process(f"""
        import json, laceleaf, test_keyed_reference_files as t
        from pr3_fakes import counts
        with laceleaf.open({bucket_path!r}) as b:
            p = b.project("alice")
            portable_plan = counts(p.plan())
            p.define("tagged", t.apply_override, over="files", reference={{"overrides": "file"}})
            redefined_plan = counts(p.plan())
            p.refresh()
            reopened_calls = t.CALLS["apply_override"]
            b.add_table(
                "overrides",
                [{{"id": "O1", "file": {f_a!r}, "label": "v2-a"}}],
                key="id",
                mode="append",
            )
            edit_plan = counts(p.plan())
            p.refresh()
            after_edit_calls = t.CALLS["apply_override"]
            rows = dict(b.sql("SELECT file, label FROM alice.tagged").fetchall())
            print(json.dumps({{
                "portable_plan": portable_plan,
                "redefined_plan": redefined_plan,
                "reopened_calls": reopened_calls,
                "edit_plan": edit_plan,
                "after_edit_calls": after_edit_calls,
                "rows": rows,
            }}))
    """)
    assert out == {
        "portable_plan": "alice.tagged: 2 reused",
        "redefined_plan": "alice.tagged: 2 reused",
        "reopened_calls": 0,
        "edit_plan": "alice.tagged: 1 to run, 1 rerun (reference changed), 1 reused",
        "after_edit_calls": 1,
        "rows": {f_a: "v2-a", f_b: "v1-b"},
    }


def test_keyed_reference_over_files_unsaved_and_parallel(b: laceleaf.Bucket, tmp_path: Path) -> None:
    CALLS.clear()
    f_a, f_b, f_c = _add_text_files(b, tmp_path, ["a.txt", "b.txt", "c.txt"])
    sha_by_file = dict(b.sql("SELECT file, sha256 FROM files").fetchall())
    b.add_table(
        "overrides",
        [
            {"id": "O1", "file": f_a, "doc_sha": sha_by_file[f_a], "label": "alpha"},
            {"id": "O2", "file": f_b, "doc_sha": sha_by_file[f_b], "label": "beta"},
        ],
        key="id",
    )

    # Unsaved run + selective session reuse on single-row edit.
    res1 = b.run(apply_override, over="files", reference={"overrides": "file"}, strict=True)
    assert (res1.processed, res1.reused) == (3, 0)
    assert {r["file"]: r["label"] for r in res1} == {
        f_a: "alpha",
        f_b: "beta",
        f_c: f"default:{f_c}",
    }

    b.add_table(
        "overrides",
        [{"id": "O1", "file": f_a, "doc_sha": sha_by_file[f_a], "label": "alpha-2"}],
        key="id",
        mode="append",
    )
    res2 = b.run(apply_override, over="files", reference={"overrides": "file"}, strict=True)
    assert (res2.processed, res2.reused) == (1, 2)
    assert {r["file"]: r["label"] for r in res2} == {
        f_a: "alpha-2",
        f_b: "beta",
        f_c: f"default:{f_c}",
    }

    # Parallel execution over a non-attribute `files` column (`sha256`).
    @laceleaf.tool(columns={"label": str})
    def by_sha(file: laceleaf.File) -> dict[str, Any]:
        rows = file.reference_rows("overrides")
        return {"label": str(rows[0]["label"]) if rows else "none"}

    rel_par = b.run(
        by_sha,
        over="files",
        reference={"overrides": ("sha256", "doc_sha")},
        into="par_sha",
        parallel=2,
        strict=True,
    )
    assert (rel_par.summary.processed, rel_par.summary.reused) == (3, 0)
    assert dict(b.sql("SELECT file, label FROM par_sha").fetchall()) == {
        f_a: "alpha-2",
        f_b: "beta",
        f_c: "none",
    }
