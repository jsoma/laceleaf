"""Saved views and ad-hoc SQL as inputs to search and runs, and the errors plain DuckDB SQL raises."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import pyarrow as pa
import pytest

import laceleaf
from laceleaf.errors import LaceleafError


def test_fts_user_column_named_laceleaf_fts_id_not_shadowed(b: laceleaf.Bucket) -> None:
    b.add_table("notes", pa.table({"id": ["n1"], "text": ["new idea"]}), key="id")

    adhoc_shadow = b.sql('SELECT text AS "_laceleaf_fts_id", id FROM notes').search("idea", column="_laceleaf_fts_id")
    assert list(adhoc_shadow.columns) == ["_laceleaf_fts_id", "id", "score"]
    assert adhoc_shadow.project('"_laceleaf_fts_id", id').fetchall() == [("new idea", "n1")]

    b.save_view("shadow_view", 'SELECT text AS "_laceleaf_fts_id", id FROM notes')
    view_shadow = b["shadow_view"].search("idea", column="_laceleaf_fts_id")
    assert list(view_shadow.columns) == ["_laceleaf_fts_id", "id", "score"]
    assert view_shadow.project('"_laceleaf_fts_id", id').fetchall() == [("new idea", "n1")]


def test_search_over_a_view_of_an_external_csv_follows_edits_across_reopen(tmp_path: Path) -> None:
    bdir = tmp_path / "fts_ext_bucket"
    ext_csv = tmp_path / "headlines.csv"
    ext_csv.write_text("unit_ref,text\narticle-1,copper\n", encoding="utf-8")

    with laceleaf.open(bdir, create=True) as b:
        b.save_view("headlines", f"SELECT * FROM read_csv({str(ext_csv)!r}, header=true)")
        assert [r[0] for r in b["headlines"].search("copper").project("unit_ref").fetchall()] == ["article-1"]

    ext_csv.write_text("unit_ref,text\narticle-1,silver\n", encoding="utf-8")
    with laceleaf.open(bdir) as b_reopen:
        assert b_reopen["headlines"].search("copper").fetchall() == []
        assert [r[0] for r in b_reopen["headlines"].search("silver").project("unit_ref").fetchall()] == ["article-1"]


@pytest.mark.parametrize("option", [{"backend": "duckdb"}, {"k": 1.5}, {"b": 0.5}, {"ignore": "[^a-z]+"}])
def test_search_refuses_options_it_does_not_have(b: laceleaf.Bucket, option: dict[str, Any]) -> None:
    b.add_table("notes", [{"id": 1, "text": "copper"}], key="id")
    with pytest.raises(TypeError):
        b["notes"].search("copper", **option)


def test_ordinary_duckdb_runtime_errors_remain_duckdb_error(b: laceleaf.Bucket) -> None:
    with pytest.raises(duckdb.Error) as exc_div:
        b.sql("SELECT 1 // 0").fetchall()
    assert not isinstance(exc_div.value, LaceleafError)

    with pytest.raises(duckdb.Error) as exc_cast:
        b.sql("SELECT CAST('x' AS INT)").fetchall()
    assert not isinstance(exc_cast.value, LaceleafError)

    with pytest.raises(duckdb.Error) as exc_custom:
        b.sql("SELECT error('ordinary user error')").fetchall()
    assert not isinstance(exc_custom.value, LaceleafError)


def test_a_saved_view_is_refused_in_using(b: laceleaf.Bucket) -> None:
    b.add_table("items", pa.table({"id": [1, 2], "keep": [True, True]}), key="id")
    b.save_view("kept_items", "SELECT unit_ref, id FROM items WHERE keep")

    @laceleaf.tool(columns={"v": int})
    def emit(row: laceleaf.Row) -> dict[str, Any]:
        return {"v": row["id"]}

    with pytest.raises(LaceleafError) as exc:
        b.run(emit, into="out", over="items", using=["kept_items"])
    assert exc.value.code == "unknown_name"
