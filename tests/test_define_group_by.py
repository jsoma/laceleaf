"""Public-API tests for `group_by=` in `Bucket.define()` and `Project.define()`."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from conftest import make_pdf
from pr3_fakes import in_new_process

import laceleaf
from laceleaf import ConfiguredTool, LaceleafError


class _CallLog:
    """Mutable call tracker (non-plain container so tool code fingerprinting ignores test telemetry)."""

    def __init__(self) -> None:
        self.items: list[Any] = []

    def append(self, value: Any) -> None:
        self.items.append(value)

    def clear(self) -> None:
        self.items.clear()

    def __len__(self) -> int:
        return len(self.items)

    def __iter__(self) -> Any:
        return iter(self.items)

    def __eq__(self, other: object) -> bool:
        return self.items == other

    def __repr__(self) -> str:
        return repr(self.items)


CALLS = _CallLog()


@laceleaf.tool(columns={"n": int, "joined": str}, input="selection")
def summarize_doc(sel: laceleaf.Selection, *, tag: str = "v1") -> dict[str, Any]:
    CALLS.append((tag, sel.group_key))
    texts = [str(r["text"]) for r in sel]
    return {
        "n": len(sel),
        "joined": f"{tag}:{' | '.join(texts)}",
        "cite": [r.cite(str(r["text"]), field="text") for r in sel],
    }


@laceleaf.tool(columns={"grp": str, "val": int})
def emit_rows(row: Any) -> dict[str, Any]:
    return {"grp": row["grp"], "val": row["val"]}


@laceleaf.tool(columns={"total": int}, input="selection")
def sum_group(sel: laceleaf.Selection) -> dict[str, Any]:
    CALLS.append(sel.group_key)
    return {"total": sum(int(r["val"]) for r in sel)}


@laceleaf.tool(columns={"n": int, "files": str}, input="selection")
def summarize_pages(sel: laceleaf.Selection) -> dict[str, Any]:
    CALLS.append(sel.group_key)
    items = sorted(f"{p.file}#p{p.number}" for p in sel)
    return {"n": len(sel), "files": ",".join(items)}


@laceleaf.tool(columns={"tag": str})
def per_unit_tag(row: Any) -> dict[str, Any]:
    CALLS.append(("unit", row["id"]))
    return {"tag": str(row["text"])}


@laceleaf.tool(columns={"total": int}, input="selection")
def sum_joined_len(sel: laceleaf.Selection) -> dict[str, Any]:
    CALLS.append(sel.group_key)
    return {"total": sum(len(str(r["joined"])) for r in sel)}


@laceleaf.tool(columns={"doubled": int})
def double_total(row: Any) -> dict[str, Any]:
    return {"doubled": int(row["total"]) * 2}


def _sample_pages() -> list[dict[str, Any]]:
    return [
        {"id": "p1", "doc": "alpha", "section": "intro", "text": "alpha intro 1"},
        {"id": "p2", "doc": "alpha", "section": "body", "text": "alpha body 2"},
        {"id": "p3", "doc": "beta", "section": "intro", "text": "beta intro 1"},
        {"id": "p4", "doc": "beta", "section": "intro", "text": "beta intro 2"},
        {"id": "p5", "doc": "gamma", "section": "body", "text": "gamma body 1"},
    ]


def test_define_group_by_single_and_multi_column(tmp_path: Path) -> None:
    CALLS.clear()
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("pages", _sample_pages(), key="id", mode="replace")

        target = b.define("by_doc", summarize_doc(tag="v1"), over="pages", group_by="doc")
        assert target == "by_doc"

        # Unrefreshed recipe exposes declared group key + tool columns and hides internal layer names.
        assert "doc" in b["by_doc"].columns and "joined" in b["by_doc"].columns
        assert b.names("layer") == {"by_doc": "layer"}

        p0 = b.plan("by_doc")
        assert p0["by_doc"].to_run == 3
        assert p0["by_doc"].reused == 0
        assert CALLS == []

        out = b.refresh("by_doc")
        assert out["by_doc"].summary.failed == 0
        assert out["by_doc"].summary.processed == 3
        assert out["by_doc"].summary.reused == 0
        assert len(CALLS) == 3

        rows = {r[0]: (r[1], r[2]) for r in b.sql("SELECT doc, n, joined FROM by_doc").fetchall()}
        assert rows == {
            "alpha": (2, "v1:alpha intro 1 | alpha body 2"),
            "beta": (2, "v1:beta intro 1 | beta intro 2"),
            "gamma": (1, "v1:gamma body 1"),
        }

        # Internal physical layer does not leak into b.names() or b.status().
        assert b.names("layer") == {"by_doc": "layer"}
        status_rows = b.status().filter("layer = 'by_doc'").project("state, group_keys").fetchall()
        assert len(status_rows) == 3
        assert all(state == "done" for state, _ in status_rows)
        assert sorted(json.loads(gk)["doc"] for _, gk in status_rows) == ["alpha", "beta", "gamma"]
        assert {l for l, in b.status().project("layer").fetchall()} == {"by_doc"}

        # Multi-column group_by=("doc", "section").
        CALLS.clear()
        b.define("by_doc_sec", summarize_doc(tag="v2"), over="pages", group_by=("doc", "section"))
        p_multi = b.plan("by_doc_sec")
        assert p_multi["by_doc_sec"].to_run == 4
        res_multi = b.refresh("by_doc_sec")
        assert res_multi["by_doc_sec"].summary.processed == 4
        multi_rows = {
            (r[0], r[1]): r[2]
            for r in b.sql("SELECT doc, section, n FROM by_doc_sec").fetchall()
        }
        assert multi_rows == {
            ("alpha", "intro"): 1,
            ("alpha", "body"): 1,
            ("beta", "intro"): 2,
            ("gamma", "body"): 1,
        }
        multi_keys = sorted(
            (json.loads(gk)["doc"], json.loads(gk)["section"])
            for gk, in b.status().filter("layer = 'by_doc_sec'").project("group_keys").fetchall()
        )
        assert multi_keys == [
            ("alpha", "body"),
            ("alpha", "intro"),
            ("beta", "intro"),
            ("gamma", "body"),
        ]


def test_define_group_by_selective_rerun_and_downstream(tmp_path: Path) -> None:
    CALLS.clear()
    rows = _sample_pages()
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("pages", rows, key="id", mode="replace")
        b.define("by_doc", summarize_doc(tag="v1"), over="pages", group_by="doc")
        b.define("totals", sum_joined_len, over="by_doc", group_by="doc")
        b.define("doubled", double_total, over="totals")

        b.refresh(strict=True)
        assert len(CALLS) == 6  # 3 for by_doc + 3 for totals

        # Edit 1 row in beta: ONLY beta reruns in by_doc, other 2 groups are reused.
        CALLS.clear()
        edited = [dict(r) for r in rows]
        edited[2]["text"] = "beta intro revised text"
        b.add_table("pages", edited, key="id", mode="replace")

        # Before refresh, beta shows out_of_date while alpha and gamma stay done.
        st = dict(b.sql("SELECT doc, state FROM by_doc_status").fetchall())
        assert st == {"alpha": "done", "beta": "out_of_date", "gamma": "done"}

        p = b.plan("by_doc")
        assert p["by_doc"].to_run == 1
        assert p["by_doc"].reused == 2

        res = b.refresh("by_doc", strict=True)
        assert res["by_doc"].summary.processed == 1
        assert res["by_doc"].summary.reused == 2
        assert CALLS == [("v1", "beta")]

        updated = b.sql("SELECT joined FROM by_doc WHERE doc = 'beta'").fetchone()
        assert updated is not None and "beta intro revised text" in updated[0]

        # Downstream stages refresh cleanly and ONLY beta reruns in totals.
        CALLS.clear()
        b.refresh("doubled", strict=True)
        assert CALLS == ["beta"]
        doubled_map = dict(b.sql("SELECT doc, doubled FROM doubled").fetchall())
        assert doubled_map["beta"] == len(updated[0]) * 2


def test_define_group_by_fresh_process_reopen_over_multipart_upstream(tmp_path: Path) -> None:
    bucket_dir = tmp_path / "b"
    with laceleaf.open(bucket_dir, create=True) as b:
        for batch in range(12):
            rows = [{"id": batch * 20 + i, "grp": f"g{i % 4}", "val": batch * 20 + i} for i in range(20)]
            b.add_table("raw", rows, key="id")
            if batch == 0:
                b.define("mid", emit_rows, over="raw")
            b.refresh("mid")
        b.define("sums", sum_group, over="mid", group_by="grp")
        res = b.refresh("sums")
        assert res["sums"].summary.processed == 4
        assert res["sums"].summary.reused == 0
        expected = dict(b.sql("SELECT grp, total FROM sums ORDER BY grp").fetchall())

    # Fresh processes must load the portable grouped recipe and reuse all 4 groups with 0 reruns.
    for _ in range(3):
        out = in_new_process(
            f"""
            import json, laceleaf, test_define_group_by as mod
            mod.CALLS.clear()
            with laceleaf.open({str(bucket_dir)!r}) as b:
                plan = b.plan("sums")["sums"]
                ref = b.refresh("sums")["sums"]
                rows = dict(b.sql("SELECT grp, total FROM sums ORDER BY grp").fetchall())
                print(json.dumps({{
                    "plan_run": plan.to_run,
                    "plan_reused": plan.reused,
                    "processed": ref.summary.processed,
                    "reused": ref.summary.reused,
                    "calls": list(mod.CALLS),
                    "rows": rows,
                }}))
            """
        )
        assert out == {
            "plan_run": 0,
            "plan_reused": 4,
            "processed": 0,
            "reused": 4,
            "calls": [],
            "rows": expected,
        }


def _layer_exists(b: laceleaf.Bucket, layer: str) -> bool:
    with b.catalog.read() as rev:
        return layer in rev.relations


def test_define_group_by_redefine_and_idempotency_and_legacy_manifest(tmp_path: Path) -> None:
    CALLS.clear()
    bucket_dir = tmp_path / "b"
    with laceleaf.open(bucket_dir, create=True) as b:
        b.add_table("pages", _sample_pages(), key="id", mode="replace")
        b.define("agg", summarize_doc(tag="v1"), over="pages", group_by="doc")
        b.refresh("agg")
        old_layer = b.plan("agg")["agg"].layer
        revision = b.catalog.head_revision()

        # Identical redefinition (string, tuple, list) writes nothing.
        b.define("agg", summarize_doc(tag="v1"), over="pages", group_by="doc")
        b.define("agg", summarize_doc(tag="v1"), over="pages", group_by=("doc",))
        b.define("agg", summarize_doc(tag="v1"), over="pages", group_by=["doc"])
        assert b.catalog.head_revision() == revision

        # Redefining with different group_by updates the recipe, reruns cleanly, and drops stale layer.
        CALLS.clear()
        b.define("agg", summarize_doc(tag="v1"), over="pages", group_by=("doc", "section"))
        assert b.plan("agg")["agg"].to_run == 4
        b.refresh("agg")
        new_layer = b.plan("agg")["agg"].layer
        assert new_layer != old_layer
        assert not _layer_exists(b, old_layer)
        assert len(b["agg"].fetchall()) == 4
        assert len(CALLS) == 4

        # Redefining to group_by=None with a per-unit tool switches cleanly.
        CALLS.clear()
        b.define("agg", per_unit_tag, over="pages", group_by=None)
        b.refresh("agg")
        assert not _layer_exists(b, new_layer)
        assert len(b["agg"].fetchall()) == 5
        assert len(CALLS) == 5
        assert b.recipe("agg")["tool"] == "per_unit_tag"

    # The saved ungrouped recipe reopens and reuses every result.
    with laceleaf.open(bucket_dir) as b2:
        p = b2.plan("agg")
        assert p["agg"].to_run == 0 and p["agg"].reused == 5
        assert len(b2["agg"].fetchall()) == 5


def test_project_define_group_by_isolation_and_reopen(tmp_path: Path) -> None:
    CALLS.clear()
    bucket_dir = tmp_path / "b"
    make_pdf(tmp_path / "a.pdf", 2)
    make_pdf(tmp_path / "b.pdf", 2)

    with laceleaf.open(bucket_dir, create=True) as b:
        b.add_files("files", [tmp_path / "a.pdf", tmp_path / "b.pdf"])
        b.format_views()

        # Two scoped projects grouping by "page": BOTH produce group key page=1 and page=2
        # with DIFFERENT member files — must stay completely isolated!
        p1 = b.project("p1", files="SELECT 'a.pdf' AS file")
        p2 = b.project("p2", files="SELECT 'b.pdf' AS file")
        assert p1.define("by_page", summarize_pages, over=b.pages("pdfs"), group_by="page") == "p1.by_page"
        assert p2.define("by_page", summarize_pages, over=b.pages("pdfs"), group_by="page") == "p2.by_page"

        p1.refresh("by_page")
        p2.refresh("by_page")

        assert dict(p1.sql("SELECT page, files FROM by_page ORDER BY page").fetchall()) == {
            1: "a.pdf#p1",
            2: "a.pdf#p2",
        }
        assert dict(p2.sql("SELECT page, files FROM by_page ORDER BY page").fetchall()) == {
            1: "b.pdf#p1",
            2: "b.pdf#p2",
        }
        assert sorted(json.loads(gk)["page"] for gk, in p1.status().project("group_keys").fetchall()) == [1, 2]
        assert sorted(json.loads(gk)["page"] for gk, in p2.status().project("group_keys").fetchall()) == [1, 2]

        # Two unscoped projects sharing the same grouped recipe compute once.
        CALLS.clear()
        u1, u2 = b.project("u1"), b.project("u2")
        u1.define("by_file", summarize_pages, over=b.pages("pdfs"), group_by="file")
        u2.define("by_file", summarize_pages, over=b.pages("pdfs"), group_by="file")
        b.refresh("u1.by_file", "u2.by_file")
        assert sorted(CALLS) == ["a.pdf", "b.pdf"]  # 2 calls total, not 4!

    # Reopen in fresh process: p1 and p2 both reuse with 0 calls and preserve isolation.
    out = in_new_process(
        f"""
        import json, laceleaf, test_define_group_by as mod
        mod.CALLS.clear()
        with laceleaf.open({str(bucket_dir)!r}) as b:
            plan = b.plan("p1.by_page", "p2.by_page")
            b.refresh("p1.by_page", "p2.by_page")
            p1_rows = dict(b.project("p1").sql("SELECT page, files FROM by_page ORDER BY page").fetchall())
            p2_rows = dict(b.project("p2").sql("SELECT page, files FROM by_page ORDER BY page").fetchall())
            print(json.dumps({{
                "p1_run": plan["p1.by_page"].to_run,
                "p2_run": plan["p2.by_page"].to_run,
                "calls": list(mod.CALLS),
                "p1_rows": p1_rows,
                "p2_rows": p2_rows,
            }}))
        """
    )
    assert out == {
        "p1_run": 0,
        "p2_run": 0,
        "calls": [],
        "p1_rows": {"1": "a.pdf#p1", "2": "a.pdf#p2"},
        "p2_rows": {"1": "b.pdf#p1", "2": "b.pdf#p2"},
    }


@pytest.mark.parametrize(
    "bad_group_by",
    [
        "",
        "   ",
        (),
        [],
        ("",),
        ("doc", ""),
        ("doc", "doc"),
        123,
        True,
        b"doc",
        ("doc", 1),
    ],
)
def test_define_group_by_invalid_argument_errors(tmp_path: Path, bad_group_by: Any) -> None:
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("pages", _sample_pages(), key="id", mode="replace")
        with pytest.raises(LaceleafError) as exc:
            b.define("bad", summarize_doc, over="pages", group_by=bad_group_by)
        assert exc.value.code == "invalid_argument"


def test_define_group_by_tool_and_column_validation_errors(tmp_path: Path) -> None:
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("pages", _sample_pages(), key="id", mode="replace")

        # Per-unit tool with group_by= is refused.
        with pytest.raises(LaceleafError) as exc_unit:
            b.define("bad_unit", per_unit_tag, over="pages", group_by="doc")
        assert exc_unit.value.code == "invalid_argument"

        # Selection-decorated tool overridden to input="unit" with group_by= is refused.
        with pytest.raises(LaceleafError) as exc_override:
            b.define("bad_override", ConfiguredTool(fn=summarize_doc, input="unit"), over="pages", group_by="doc")
        assert exc_override.value.code == "invalid_argument"

        # batch= with group_by= is refused.
        with pytest.raises(LaceleafError) as exc_batch:
            b.define("bad_batch", summarize_doc, over="pages", group_by="doc", batch=2)
        assert exc_batch.value.code == "invalid_argument"

        # Missing group_by column is refused.
        with pytest.raises(LaceleafError) as exc_col:
            b.define("bad_col", summarize_doc, over="pages", group_by="nonexistent")
        assert exc_col.value.code == "invalid_argument"

        # Selection tool without group_by= keeps existing refusal.
        with pytest.raises(LaceleafError) as exc_sel:
            b.define("bad_sel", summarize_doc, over="pages")
        assert exc_sel.value.code == "invalid_argument"
        assert "run selection tools with run()" in str(exc_sel.value)


def test_define_group_by_where_using_errors_and_shrinking_project(tmp_path: Path) -> None:
    CALLS.clear()
    make_pdf(tmp_path / "a.pdf", 2)
    make_pdf(tmp_path / "b.pdf", 2)

    @laceleaf.tool(columns={"joined": str}, input="selection")
    def combine_with_using(sel: laceleaf.Selection) -> dict[str, Any]:
        if sel.group_key == "beta":
            raise ValueError("beta boom")
        tags = sorted(str(item["tag"]) for item in sel.using["tags"])
        return {"joined": "+".join(tags)}

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("pages", _sample_pages(), key="id", mode="replace")
        b.define("tags", per_unit_tag, over="pages")
        b.define("combined", combine_with_using, over="pages", where="doc <> 'gamma'", using="tags", group_by="doc")

        plan0 = b.plan("combined")
        assert plan0["tags"].to_run == 5
        assert plan0["combined"].pending == "tags"

        out = b.refresh("combined")
        assert out["combined"].summary.with_results == 1
        assert out["combined"].summary.failed == 1
        assert b.sql("SELECT doc, joined FROM combined").fetchall() == [
            ("alpha", "alpha body 2+alpha intro 1"),
        ]
        err_rows = b.errors().filter("layer = 'combined'").project("state, code, group_keys").fetchall()
        assert len(err_rows) == 1
        assert err_rows[0][0] == "failed" and err_rows[0][1] == "tool_error"
        assert json.loads(err_rows[0][2]) == {"doc": "beta"}

        # Project with shrinking files= drops removed group from view and marks status out_of_date until refresh.
        b.add_files("files", [tmp_path / "a.pdf", tmp_path / "b.pdf"])
        b.format_views()
        b.add_table("assignment", [{"id": 1, "file": "a.pdf"}, {"id": 2, "file": "b.pdf"}], key="id", mode="replace")
        desk = b.project("desk", files="SELECT file FROM assignment")
        desk.define("by_file", summarize_pages, over=b.pages("pdfs"), group_by="file")
        desk.refresh("by_file", strict=True)
        assert sorted(f for f, in desk.sql("SELECT file FROM by_file").fetchall()) == ["a.pdf", "b.pdf"]

        b.add_table("assignment", [{"id": 1, "file": "a.pdf"}], key="id", mode="replace")
        assert desk.sql("SELECT file FROM by_file").fetchall() == [("a.pdf",)]
        assert dict(desk.sql("SELECT file, state FROM by_file_status").fetchall()) == {
            "a.pdf": "done",
            "b.pdf": "out_of_date",
        }
        desk.refresh("by_file", strict=True)
        assert dict(desk.sql("SELECT file, state FROM by_file_status").fetchall()) == {"a.pdf": "done"}


def test_define_group_by_changed_group_stays_visible_and_out_of_date_before_refresh(tmp_path: Path) -> None:
    """Blocker 1: editing a group's sole member (or adding/replacing members) keeps the group in the view and
    marks it out_of_date in `_status` before refresh, matching `run(..., group_by=)` — including with `where=`
    and project `files=` filtering."""
    pages_v1 = [
        {"id": "p1", "doc": "a", "text": "a1"},
        {"id": "p2", "doc": "a", "text": "a2"},
        {"id": "p3", "doc": "b", "text": "b1"},
        {"id": "p4", "doc": "c", "text": "c1"},
    ]
    pages_v2 = [
        {"id": "p1", "doc": "a", "text": "a1 edited"},
        {"id": "p2", "doc": "a", "text": "a2"},
        {"id": "p3", "doc": "b", "text": "b1 edited"},
        {"id": "p4", "doc": "c", "text": "c1"},
    ]
    pages_v3 = [
        {"id": "p1", "doc": "a", "text": "a1 edited"},
        {"id": "p2", "doc": "a", "text": "a2"},
        {"id": "p9", "doc": "b", "text": "b9 replacement"},
        {"id": "p4", "doc": "c", "text": "c1"},
        {"id": "p5", "doc": "c", "text": "c2 added"},
    ]

    make_pdf(tmp_path / "a.pdf", ["a page 1", "a page 2"])
    make_pdf(tmp_path / "b.pdf", ["b page 1", "b page 2"])

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("pages", pages_v1, key="id", mode="replace")
        b.run(summarize_doc, over="pages", into="run_rec", group_by="doc")
        b.define("rec", summarize_doc, over="pages", group_by="doc")
        b.define("rec_where", summarize_doc, over="pages", where="doc <> 'c'", group_by="doc")
        b.refresh("rec", "rec_where", strict=True)

        # Edit p1 (one of two in group 'a') and p3 (sole member of group 'b'): both stay visible and out_of_date.
        b.add_table("pages", pages_v2, key="id", mode="replace")

        run_docs = sorted(d for d, in b.sql("SELECT doc FROM run_rec").fetchall())
        rec_docs = sorted(d for d, in b.sql("SELECT doc FROM rec").fetchall())
        assert run_docs == ["a", "b", "c"]
        assert rec_docs == run_docs

        run_status = dict(b.sql("SELECT doc, state FROM run_rec_status").fetchall())
        rec_status = dict(b.sql("SELECT doc, state FROM rec_status").fetchall())
        assert run_status == {"a": "out_of_date", "b": "out_of_date", "c": "done"}
        assert rec_status == run_status

        # Filtered recipe (`where=`) also keeps changed sole-member group 'b' visible and out_of_date.
        assert sorted(d for d, in b.sql("SELECT doc FROM rec_where").fetchall()) == ["a", "b"]
        assert dict(b.sql("SELECT doc, state FROM rec_where_status").fetchall()) == {
            "a": "out_of_date",
            "b": "out_of_date",
        }

        b.refresh("rec", strict=True)
        b.run(summarize_doc, over="pages", into="run_rec", group_by="doc")

        # Replacing p3 with new row p9 in group 'b', and adding p5 to group 'c', both stay visible and out_of_date.
        b.add_table("pages", pages_v3, key="id", mode="replace")
        assert sorted(d for d, in b.sql("SELECT doc FROM rec").fetchall()) == ["a", "b", "c"]
        assert dict(b.sql("SELECT doc, state FROM rec_status").fetchall()) == {
            "a": "done",
            "b": "out_of_date",
            "c": "out_of_date",
        }
        assert dict(b.sql("SELECT doc, state FROM rec_status").fetchall()) == dict(
            b.sql("SELECT doc, state FROM run_rec_status").fetchall()
        )

        # Project with `files=` scope: replacing b.pdf content in place keeps b.pdf in view and marks out_of_date.
        b.add_files("files", [tmp_path / "a.pdf", tmp_path / "b.pdf"])
        b.format_views()
        b.add_table("assignment", [{"id": 1, "file": "a.pdf"}, {"id": 2, "file": "b.pdf"}], key="id", mode="replace")
        desk = b.project("desk", files="SELECT file FROM assignment")
        desk.define("by_file", summarize_pages, over=b.pages("pdfs"), group_by="file")
        desk.refresh("by_file", strict=True)

        make_pdf(tmp_path / "b.pdf", ["b page 1 revised", "b page 2 revised"])
        b.add_files("files", [tmp_path / "a.pdf", tmp_path / "b.pdf"])
        assert sorted(f for f, in desk.sql("SELECT file FROM by_file").fetchall()) == ["a.pdf", "b.pdf"]
        assert dict(desk.sql("SELECT file, state FROM by_file_status").fetchall()) == {
            "a.pdf": "done",
            "b.pdf": "out_of_date",
        }


def test_define_group_by_redefine_emits_plan_rerun_reason(tmp_path: Path) -> None:
    """Blocker 2: changing group_by columns (or switching to per-unit) emits a rerun (...) reason in plan()."""
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table(
            "pages",
            [
                {"id": "p1", "doc": "a", "text": "t1"},
                {"id": "p2", "doc": "a", "text": "t1"},
                {"id": "p3", "doc": "b", "text": "t2"},
                {"id": "p4", "doc": "c", "text": "t3"},
            ],
            key="id",
            mode="replace",
        )
        b.define("g", summarize_doc, over="pages", group_by="doc")
        b.refresh("g", strict=True)

        # Change group_by from "doc" to ["doc", "text"] (3 groups, all replacing previous results).
        b.define("g", summarize_doc, over="pages", group_by=["doc", "text"])
        p = b.plan("g")
        assert p["g"].to_run == 3
        assert p["g"].rerun == {"settings changed": 3}
        assert "3 rerun (settings changed)" in str(p)

        out = b.refresh("g", strict=True)
        assert out["g"].summary.rerun == {"settings changed": 3}

        # Switch from grouped selection tool to per-unit tool: emits rerun (tool changed).
        b.define("g", per_unit_tag, over="pages", group_by=None)
        p2 = b.plan("g")
        assert p2["g"].to_run == 4
        assert p2["g"].rerun == {"tool changed": 4}
        assert "4 rerun (tool changed)" in str(p2)


def test_define_group_by_keyed_reference_column_checked_at_define(tmp_path: Path) -> None:
    """Blocker 3: keyed reference left column not in group_by fails immediately at define(), leaving bucket clean."""
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("pages", _sample_pages(), key="id", mode="replace")
        b.add_table("labels", [{"id": 1, "doc": "alpha", "text": "alpha intro 1"}], key="id", mode="replace")
        b.define("good", summarize_doc, over="pages", group_by="doc")

        with pytest.raises(LaceleafError) as exc:
            b.define("bad_ref", summarize_doc, over="pages", group_by="doc", reference={"labels": ("text", "text")})
        assert exc.value.code == "invalid_argument"
        assert "must be among group_by columns" in str(exc.value)
        assert "bad_ref" not in b.names()

        # Bare refresh() succeeds cleanly because the bad recipe was never stored.
        res = b.refresh(strict=True)
        assert set(res) == {"good"}


def test_define_and_run_group_by_unit_ref_refused_consistently(tmp_path: Path) -> None:
    """Blocker 4: group_by='unit_ref' is refused identically by define(), run(), plan(), and per()."""
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("pages", _sample_pages(), key="id", mode="replace")

        with pytest.raises(LaceleafError) as exc_def:
            b.define("x2", summarize_doc, over="pages", group_by="unit_ref")
        assert exc_def.value.code == "invalid_argument"
        assert "x2" not in b.names()

        with pytest.raises(LaceleafError) as exc_run:
            b.run(summarize_doc, over="pages", into="r_u", group_by="unit_ref")
        assert exc_run.value.code == "invalid_argument"
        assert "r_u" not in b.names()

        with pytest.raises(LaceleafError) as exc_plan:
            b.plan(summarize_doc, over="pages", into="r_u", group_by="unit_ref")
        assert exc_plan.value.code == "invalid_argument"

        with pytest.raises(LaceleafError) as exc_per:
            b["pages"].per("unit_ref")
        assert exc_per.value.code == "invalid_argument"


