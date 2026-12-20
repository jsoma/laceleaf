"""Tests for O(N) flattened citation view binding (`citations/sql.py`) and scoped `plan.pin` (`plan.py`)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pyarrow as pa
import pytest
from conftest import make_pdf

import laceleaf
from laceleaf.citations import sql as citations_sql
from laceleaf.core import bind as core_bind
from laceleaf.pipeline.plan import Plan


@laceleaf.tool(columns={"text": str}, version=1)
def _fake_ocr(page: Any) -> dict[str, Any]:
    text = page.text().strip()
    return {"text": text, "cite": page.cite(text)}


@laceleaf.tool(columns={"val": str}, version=1)
def _relay_cite(row: Any) -> dict[str, Any]:
    field = "text" if "text" in row else "val"
    return {"val": row[field], "cite": row.cite(row[field], field=field)}


@laceleaf.tool(columns={"val": str}, version=1)
def _mid_no_cite(row: Any) -> dict[str, Any]:
    return {"val": row["val"]}


@laceleaf.tool(columns={"val": str}, version=1)
def _list_cite_relay(row: Any) -> dict[str, Any]:
    return {
        "val": row["val"],
        "cite": [
            row.cite(row["val"], field="val", label="list_a"),
            row.cite(row["val"][:4], field="val", label="list_b"),
        ],
    }


@laceleaf.tool(columns={"val": str, "cite_a": "cite", "cite_b": "cite"}, version=1)
def _multi_cite_leaf(row: Any) -> dict[str, Any]:
    return {
        "val": row["val"],
        "cite_a": row.cite(row["val"], field="val", label="scalar_a"),
        "cite_b": row.cite(row["val"][:4], field="val", label="scalar_b"),
    }


@laceleaf.tool(columns={"out": str}, version=1)
def _echo(row: Any) -> dict[str, str]:
    return {"out": f"seen:{row['v']}"}


def _query_fallback_citation_views(
    b: laceleaf.Bucket, monkeypatch: pytest.MonkeyPatch
) -> tuple[list[tuple[Any, ...]], list[tuple[Any, ...]], dict[str, str]]:
    """Bind a fresh connection with O(N) flattening disabled to get the exact reference SQL outputs."""
    orig_bind = citations_sql.bind_citation_views
    calls = 0

    def _bind_unflattened(*args: Any, **kwargs: Any) -> None:
        nonlocal calls
        calls += 1
        kwargs["data_dir"] = None
        orig_bind(*args, **kwargs)

    view_sql: dict[str, str] = {}
    with monkeypatch.context() as mp:
        mp.setattr(citations_sql, "bind_citation_views", _bind_unflattened)
        with b.core._read_rev() as rev:
            con = core_bind.bind_connection(b.core, rev, view_sql=view_sql)
            try:
                assert calls == 1
                cp = sorted(con.execute(f"SELECT unit_ref, page FROM {citations_sql._CITE_PAGES}").fetchall())
                cit = sorted(con.execute('SELECT * FROM main."citations"').fetchall())
                return cp, cit, view_sql
            finally:
                con.close()


def _query_flattened_citation_views(
    b: laceleaf.Bucket,
) -> tuple[list[tuple[Any, ...]], list[tuple[Any, ...]], dict[str, str]]:
    """Bind a fresh connection with O(N) flattening enabled and capture created view SQL."""
    view_sql: dict[str, str] = {}
    with b.core._read_rev() as rev:
        con = core_bind.bind_connection(b.core, rev, view_sql=view_sql)
        try:
            cp = sorted(con.execute(f"SELECT unit_ref, page FROM {citations_sql._CITE_PAGES}").fetchall())
            cit = sorted(con.execute('SELECT * FROM main."citations"').fetchall())
            return cp, cit, view_sql
        finally:
            con.close()


def _install_bind_spies(monkeypatch: pytest.MonkeyPatch) -> tuple[list[str], list[int]]:
    bound_views: list[str] = []
    cite_binds = [0]
    orig_bind_rel = core_bind._bind_relation_view
    orig_bind_cit = citations_sql.bind_citation_views

    def _spy_rel(core: Any, con: Any, rev: Any, name: str, *args: Any, **kwargs: Any) -> bool:
        bound_views.append(name)
        return orig_bind_rel(core, con, rev, name, *args, **kwargs)

    def _spy_cit(*args: Any, **kwargs: Any) -> None:
        cite_binds[0] += 1
        orig_bind_cit(*args, **kwargs)

    monkeypatch.setattr(core_bind, "_bind_relation_view", _spy_rel)
    monkeypatch.setattr(citations_sql, "bind_citation_views", _spy_cit)
    return bound_views, cite_binds


def _drain_idle(b: laceleaf.Bucket) -> None:
    b.core.close()
    b.core._closed = False


def test_flattened_citation_views_match_fallback_across_chains_overwrites_and_deletes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Flattened O(N) `main.citations` and `_laceleaf.cite_pages` match view-expanded SQL across chains, edits, and deletes."""
    pdf_a = make_pdf(tmp_path / "a.pdf", ["Alpha page one", "Alpha page two"])
    pdf_b = make_pdf(tmp_path / "b.pdf", ["Beta page one"])

    mode = "v1"

    @laceleaf.tool(columns={"val": str}, tag=lambda _s: mode)
    def _editable_relay(row: Any) -> list[dict[str, Any]]:
        if mode == "v2" and "two" in row["val"]:
            return []
        return [{"val": row["val"], "cite": row.cite(row["val"], field="val")}]

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_files("scans", [pdf_a, pdf_b], root=tmp_path)
        b.add_table("notes", [{"id": 1, "text": "note one"}, {"id": 2, "text": "note two"}], key="id")

        b.pages("scans").run(_fake_ocr, into="page_text", strict=True)
        b.run(_relay_cite, over="page_text", into="r0", strict=True)
        b.run(_editable_relay, over="r0", into="r1", strict=True)
        b.run(_mid_no_cite, over="r1", into="r2_nocite", strict=True)
        b.run(_list_cite_relay, over="r2_nocite", into="r3_list", strict=True)
        b.run(_multi_cite_leaf, over="r3_list", into="r4_multi", strict=True)
        b.run(_relay_cite, over="notes", into="t0", strict=True)
        b.run(_relay_cite, over="t0", into="t1", strict=True)

        flat_cp, flat_cit, flat_sql = _query_flattened_citation_views(b)
        ref_cp, ref_cit, ref_sql = _query_fallback_citation_views(b, monkeypatch)
        assert flat_cp == ref_cp and len(flat_cp) > 0
        assert flat_cit == ref_cit and len(flat_cit) > 0
        view = f'{citations_sql.CITATION_VIEW_KEY}:main."citations"'
        assert flat_sql[view] != ref_sql[view]   # the two connections really used different SQL
        assert b.sql("SELECT list_sort(list(cite_page(cite))) FROM r1").fetchone() == ([1, 1, 2],)

        # Multi-part overwrite on mid-chain layer `r1` exercises QUALIFY _laceleaf_seq dedup + deleted rows.
        mode = "v2"
        b.run(_editable_relay, over="r0", into="r1", strict=True)
        flat_cp2, flat_cit2, _ = _query_flattened_citation_views(b)
        ref_cp2, ref_cit2, _ = _query_fallback_citation_views(b, monkeypatch)
        assert flat_cp2 == ref_cp2
        assert flat_cit2 == ref_cit2
        assert len(flat_cit2) < len(flat_cit)

        # Upstream deletes on both file collection and plain table cascade through all flattened layers.
        b.drop_files("scans", ["b.pdf"])
        b.delete_rows("notes", [2])
        flat_cp3, flat_cit3, _ = _query_flattened_citation_views(b)
        ref_cp3, ref_cit3, _ = _query_fallback_citation_views(b, monkeypatch)
        assert flat_cp3 == ref_cp3
        assert flat_cit3 == ref_cit3
        assert len(flat_cit3) < len(flat_cit2)


def test_scoped_plan_pin_skips_sibling_projects_and_unused_citations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`build_spec` / `plan.pin` binds only needed targets, skipping sibling projects and citations unless used."""
    @laceleaf.tool(columns={"n": int}, version=1)
    def _count_cites(row: Any) -> dict[str, int]:
        return {"n": len(row.reference["c_view"].fetchall())}

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("items", [{"id": 1, "v": "one"}, {"id": 2, "v": "two"}], key="id")
        b.add_files("pdfs", [make_pdf(tmp_path / "doc.pdf", ["Page one text"])], root=tmp_path)
        b.pages("pdfs").run(_fake_ocr, into="ocr_pages", strict=True)
        b.save_view("c_view", "SELECT cite, quote FROM citations")

        desk = b.project("desk")
        desk.project("alice")
        bob = desk.project("bob")
        b.core.save_view("desk.alice.only_alice", "SELECT unit_ref, id, v FROM items WHERE id = 1")
        b.core.save_view("desk.bob.only_bob", "SELECT unit_ref, id, v FROM items WHERE id = 2")
        bob.define("bob_out", _echo, over="only_bob")

        bound_views, cite_binds = _install_bind_spies(monkeypatch)
        _drain_idle(b)
        p_bob = bob.plan("bob_out")
        assert next(iter(p_bob.values())).to_run == 1
        assert not any(n.startswith("desk.alice.") for n in bound_views), bound_views
        assert cite_binds[0] == 0

        with pytest.raises(laceleaf.LaceleafError) as exc_ddl:
            b.plan(_echo, over="DROP TABLE items")
        assert exc_ddl.value.code == "read_only"
        with pytest.raises(laceleaf.LaceleafError) as exc_bad:
            b.plan(_echo, over="SELECT * FROM nonexistent_rel")
        assert exc_bad.value.code == "invalid_sql"
        assert cite_binds[0] == 0

        p_cp = b.plan(_echo, over="SELECT unit_ref, text AS v FROM ocr_pages WHERE cite_page(cite) = 1")
        assert isinstance(p_cp, Plan) and p_cp.to_run == 1
        assert cite_binds[0] >= 1

        _drain_idle(b)
        cite_binds[0] = 0
        p_ref = b.plan(_count_cites, over="items", reference="c_view", into="cite_counts")
        assert isinstance(p_ref, Plan) and p_ref.to_run == 2
        assert cite_binds[0] >= 1


def test_scoped_plan_pin_handles_arrow_literal_refs_and_unsaved_preview_reuse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Scoped `plan.pin` dynamically binds Arrow/literal `unit_ref` homes and includes compatible saved layers for preview reuse."""
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("items", [{"id": 1, "v": "one"}, {"id": 2, "v": "two"}], key="id")
        row = b.sql("SELECT unit_ref FROM items WHERE id = 1").fetchone()
        assert row is not None
        item1_ref = str(row[0])

        _, cite_binds = _install_bind_spies(monkeypatch)
        _drain_idle(b)
        p_arrow = b.plan(_echo, over=pa.table({"unit_ref": [item1_ref], "v": ["one"]}), into="from_arrow")
        assert isinstance(p_arrow, Plan) and p_arrow.to_run == 1
        assert cite_binds[0] == 0

        _drain_idle(b)
        p_lit = b.plan(_echo, over=f"SELECT '{item1_ref}' AS unit_ref, 'one' AS v", into="from_lit")
        assert isinstance(p_lit, Plan) and p_lit.to_run == 1
        assert cite_binds[0] == 0

        b.run(_echo, over="items", into="saved_echo", strict=True)
        _drain_idle(b)
        cite_binds[0] = 0
        p_preview = b.plan(_echo, over="items")
        assert isinstance(p_preview, Plan) and p_preview.reused == 2 and p_preview.to_run == 0
        assert cite_binds[0] == 0


def test_bind_citation_views_direct_datadir_quotes_spaces_and_fallback(tmp_path: Path) -> None:
    """Direct `data_dir` handles quoted/spaced paths without querying `duckdb_views()`, and `data_dir=None` falls back."""
    bucket_dir = tmp_path / "O'Brien's desk" / "case files"
    pdf_path = make_pdf(tmp_path / "quote's doc.pdf", ["First page text", "Second page text"])

    with laceleaf.open(bucket_dir, create=True) as b:
        b.add_files("scans", [pdf_path], root=tmp_path)
        b.pages("scans").run(_fake_ocr, into="page_text", strict=True)
        b.run(_relay_cite, over="page_text", into="r0", strict=True)
        b.run(_relay_cite, over="r0", into="r1", strict=True)

        assert b.sql("SELECT list_sort(list(cite_page(cite))) FROM r1").fetchone() == ([1, 2],)

        with b.core._read_rev() as rev:
            bound_names, _, deferred = core_bind._binding_closure(rev, None)
            con = core_bind.bind_connection(b.core, rev)
            try:
                executed_sql: list[str] = []

                class _RecordingConn:
                    def execute(self, sql: str, *args: Any, **kwargs: Any) -> Any:
                        executed_sql.append(sql)
                        return con.execute(sql, *args, **kwargs)

                proxy: Any = _RecordingConn()
                flat_sql: dict[str, str] = {}
                citations_sql.bind_citation_views(
                    proxy, rev, deferred, bound_names, flat_sql, data_dir=b.core.data_dir,
                )
                assert executed_sql
                assert all("duckdb_views" not in sql.lower() for sql in executed_sql)

                flat_cp = sorted(con.execute(f"SELECT unit_ref, page FROM {citations_sql._CITE_PAGES}").fetchall())
                flat_cit = sorted(con.execute('SELECT * FROM main."citations"').fetchall())
                assert len(flat_cp) > 0 and len(flat_cit) > 0

                fallback_sql: dict[str, str] = {}
                citations_sql.bind_citation_views(
                    proxy, rev, deferred, bound_names, fallback_sql, data_dir=None,
                )
                for relation in ('main."citations"', citations_sql._CITE_PAGES):
                    view = f"{citations_sql.CITATION_VIEW_KEY}:{relation}"
                    assert flat_sql[view] != fallback_sql[view]
                assert all("duckdb_views" not in sql.lower() for sql in executed_sql)

                fallback_cp = sorted(con.execute(f"SELECT unit_ref, page FROM {citations_sql._CITE_PAGES}").fetchall())
                fallback_cit = sorted(con.execute('SELECT * FROM main."citations"').fetchall())
                assert fallback_cp == flat_cp
                assert fallback_cit == flat_cit
            finally:
                con.close()
