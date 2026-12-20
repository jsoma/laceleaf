"""Parameterized b.sql(query, params=...), saved views, and recipe and status views over changing inputs."""
from pathlib import Path
from typing import Any

import pyarrow as pa
import pytest

import laceleaf
from laceleaf.core.engine import Core, export_static_manifest
from laceleaf.storage.sqlite import SQLiteCatalog


def test_sql_params_and_read_only(b):
    b.add_table("notes", pa.table({
        "id": [1, 2, 3],
        "text": ["10% water hike", "100 pages", "budget vote"],
    }), key="id")

    @laceleaf.tool(columns={"vec": list[float]})
    def embed(row):
        return {"vec": [1.0, 0.0] if row["id"] == 1 else [0.0, 1.0]}

    b.run(embed, over="notes", into="vecs")

    # Named and positional params, literal contains(), and DOUBLE[] vector similarity
    assert b.sql(
        "SELECT id FROM notes WHERE contains(lower(text), lower($q))",
        params={"q": "10%"},
    ).fetchall() == [(1,)]

    assert b.sql("SELECT id FROM notes WHERE id = $1", params=[2]).fetchall() == [(2,)]

    top = b.sql(
        "SELECT n.id FROM vecs v JOIN notes n ON n.unit_ref = v.input_unit_ref "
        "ORDER BY list_cosine_similarity(v.vec, $q::DOUBLE[]) DESC LIMIT 1",
        params={"q": [1.0, 0.0]},
    ).fetchone()[0]
    assert top == 1

    for invalid_sql, expected in [
        ("CREATE TABLE nope AS SELECT 1", "read_only"),
        ("SELECT 1; SELECT 2", "read_only"),
        ("SELECT * FROM no_such_table", "invalid_sql"),
    ]:
        with pytest.raises(laceleaf.LaceleafError) as e:
            b.sql(invalid_sql)
        assert e.value.code == expected

    with pytest.raises(laceleaf.LaceleafError) as e:
        b.sql("SELECT $1", params="not-a-list-or-dict")
    assert e.value.code == "invalid_argument"


def test_join_using_dependencies_follow_schema_changes(b):
    for name in ("items", "labels"):
        b.add_table(name, pa.table({"id": [1], "name": [name]}), key="id")
    sql = "SELECT id FROM items JOIN labels USING (id)"
    b.save_view("matches", sql)
    assert b.sql("SELECT * FROM matches").fetchall() == [(1,)]

    with pytest.raises(laceleaf.LaceleafError, match="matches"):
        b.drop("labels")
    b.drop_view("matches")
    b.drop("labels")
    with pytest.raises(laceleaf.LaceleafError):
        b.save_view("another", sql)
    b.add_table("labels", pa.table({"id": [1], "new_field": ["tag"]}), key="id")
    b.save_view("another", "SELECT new_field FROM items JOIN labels USING (id)")
    assert b.sql("SELECT * FROM another").fetchall() == [("tag",)]


@pytest.fixture
def core_env(tmp_path: Path) -> tuple[SQLiteCatalog, Core]:
    root = tmp_path / "bucket"
    cat = SQLiteCatalog(root)
    return cat, Core(cat, root)


def _cols(schema: Any) -> list[str]:
    return [c for c, _ in schema]


def test_redefining_a_view_refreshes_the_schema_of_views_that_read_it(core_env) -> None:
    cat, core = core_env
    core.write_keyed("base", [{"id": 1}], keys=["id"])
    core.save_view("v1", "SELECT id, 'a' AS x FROM base")
    core.save_view("v2", "SELECT * FROM v1")
    core.save_view("v3", "SELECT * FROM v2")
    with cat.read() as rev:
        assert _cols(rev.relations["v3"].schema) == ["id", "x"]

    core.save_view("v1", "SELECT id, 42 AS x, 'extra' AS y, 'u' AS unit_ref FROM base")
    with cat.read() as rev:
        for name in ("v1", "v2", "v3"):
            assert _cols(rev.relations[name].schema) == ["id", "x", "y", "unit_ref"], name
            assert dict(rev.relations[name].schema)["x"] == "INTEGER"
            assert rev.relations[name].meta["has_unit_ref"] is True
        manifest = export_static_manifest(rev)
    for name in ("v2", "v3"):
        assert _cols(manifest["relations"][name]["schema"]) == ["id", "x", "y", "unit_ref"]
        assert manifest["relations"][name]["meta"]["has_unit_ref"] is True


def test_project_namespace_switching_and_shadowing_no_stale_views(b: laceleaf.Bucket, tmp_path: Path) -> None:
    """Overriding an inherited recipe in a child project invalidates cached binds and switches views cleanly."""
    (tmp_path / "a.txt").write_text("alpha")
    (tmp_path / "b.txt").write_text("beta")
    b.add_files("docs", [tmp_path / "a.txt", tmp_path / "b.txt"])

    @laceleaf.tool(columns={"tag": "str"})
    def root_s0(f: laceleaf.File) -> dict[str, str]:
        return {"tag": f"root:{f.file}"}

    @laceleaf.tool(columns={"tag": "str"})
    def desk_s0(f: laceleaf.File) -> dict[str, str]:
        return {"tag": f"desk:{f.file}"}

    @laceleaf.tool(columns={"out": "str"})
    def child_s1(row: laceleaf.Row) -> dict[str, str]:
        return {"out": f"seen:{row['tag']}"}

    b.define("s0", root_s0, over="docs")
    b.define("s1", child_s1, over="SELECT * FROM s0")
    desk = b.project("desk")
    desk.define("s1", child_s1, over="SELECT * FROM s0")
    b.refresh()

    # Before shadowing, desk.s1 resolves unqualified `s0` to main.s0 via search_path
    assert sorted(desk.sql("SELECT out FROM s1").fetchall()) == [("seen:root:a.txt",), ("seen:root:b.txt",)]

    # Shadow s0 in `desk`; desk.s1 must rebind to desk.s0 instead of reusing main.s0's cached bind
    desk.define("s0", desk_s0, over="docs")
    desk.refresh("s1")
    assert sorted(desk.sql("SELECT out FROM s1").fetchall()) == [("seen:desk:a.txt",), ("seen:desk:b.txt",)]
    assert sorted(b.sql("SELECT out FROM s1").fetchall()) == [("seen:root:a.txt",), ("seen:root:b.txt",)]

    # Scoped nested project inherits desk's shadowed views for only its files
    sub = desk.project("sub", files="SELECT file FROM docs WHERE file = 'a.txt'")
    sub.refresh("s1")
    assert sub.sql("SELECT out FROM s1").fetchall() == [("seen:desk:a.txt",)]


def test_held_views_and_republish_update_immediately_before_downstream(b: laceleaf.Bucket) -> None:
    """When a redefined stage switches from a held view to a newly settled layer, downstream stages see the new rows,
    and a snapshot keeps the old ones."""
    b.add_table("items", pa.table({"id": [1, 2], "text": ["a", "b"]}), key="id")

    @laceleaf.tool(columns={"val": "str"})
    def v1(row: laceleaf.Row) -> dict[str, str]:
        return {"val": f"v1:{row['text']}"}

    @laceleaf.tool(columns={"val": "str"})
    def v2_failing(row: laceleaf.Row) -> dict[str, str]:
        if row["id"] == 2:
            raise RuntimeError("boom")
        return {"val": f"v2:{row['text']}"}

    @laceleaf.tool(columns={"val": "str"})
    def v3_fixed(row: laceleaf.Row) -> dict[str, str]:
        return {"val": f"v3:{row['text']}"}

    @laceleaf.tool(columns={"downstream": "str"})
    def consume(row: laceleaf.Row) -> dict[str, str]:
        return {"downstream": f"got:{row['val']}"}

    b.define("s0", v1, over="items")
    b.define("s1", consume, over="SELECT * FROM s0")
    b.refresh()
    assert sorted(b.sql("SELECT id, downstream FROM s1").fetchall()) == [(1, "got:v1:a"), (2, "got:v1:b")]
    b.snapshot("before")

    # Redefine s0 with a failing tool: s0 must keep showing its held v1 rows as out_of_date
    b.define("s0", v2_failing, over="items")
    b.refresh()
    assert sorted(b.sql("SELECT id, val FROM s0").fetchall()) == [(1, "v1:a"), (2, "v1:b")]
    assert b.sql("SELECT DISTINCT state FROM s0_status").fetchall() == [("out_of_date",)]

    # Fix s0: refresh() must publish s0 immediately before running s1 so s1 reads v3 (not held v1)
    b.define("s0", v3_fixed, over="items")
    b.refresh()
    assert sorted(b.sql("SELECT id, val FROM s0").fetchall()) == [(1, "v3:a"), (2, "v3:b")]
    assert sorted(b.sql("SELECT id, downstream FROM s1").fetchall()) == [(1, "got:v3:a"), (2, "got:v3:b")]
    assert b.sql("SELECT DISTINCT state FROM s0_status").fetchall() == [("done",)]
    assert b.sql("SELECT DISTINCT state FROM s1_status").fetchall() == [("done",)]
    with laceleaf.open(b.path, snapshot="before") as snap:
        assert sorted(snap.sql("SELECT id, downstream FROM s1").fetchall()) == [(1, "got:v1:a"), (2, "got:v1:b")]
        assert snap.sql("SELECT DISTINCT state FROM s1_status").fetchall() == [("done",)]


@laceleaf.tool(columns={"sig": str})
def extract_signal(row):
    return {"sig": f"sig:{row['body']}"}


def test_recipe_status_and_layer_status_union_all_branches_parity(b):
    """Both branches of recipe_status UNION ALL (in-scope + left-scope out_of_date) and
    main.<layer>_status UNION ALL (tracked + version-bumped out_of_date) return exact rows."""
    b.add_table(
        "docs",
        pa.table({"id": [1, 2, 3], "body": ["a", "b", "c"], "keep": [1, 1, 0]}),
        key="id",
    )
    b.save_view("active_docs", "SELECT * FROM docs WHERE keep = 1")
    desk = b.project("desk")
    desk.define("signals", extract_signal, over="active_docs")
    b.refresh("desk.signals")

    # Initially ids 1 and 2 are in-scope and done.
    before = dict(b.sql("SELECT unit_ref, state FROM desk.signals_status").fetchall())
    assert len(before) == 2
    assert set(before.values()) == {"done"}

    # 1) Edit id=1's body (bumps unit_ref version .0 -> .1, testing main.<layer>_status branch 2)
    # 2) Narrow active_docs to drop id=2 without editing id=2 (leaves live selection while keeping .0,
    #    testing recipe_status UNION ALL branch 2 with intact prior attempt)
    b.add_table(
        "docs",
        pa.table({"id": [1, 2, 3], "body": ["a_edited", "b", "c"], "keep": [1, 1, 0]}),
        key="id",
    )
    b.save_view("active_docs", "SELECT * FROM docs WHERE keep = 1 AND id != 2")

    # Check desk.signals_status
    phys = b.sql("SELECT unit_ref, state, last_attempt FROM desk.signals_status").fetchall()
    by_entity = {u.rsplit(".", 1)[0]: (u, st, att) for u, st, att in phys}
    assert len(by_entity) == 2

    # id=1 was version-bumped (.0 -> .1): current unit_ref ends in .1, state='out_of_date', last_attempt IS NULL
    ref1, st1, att1 = by_entity["docs:1"]
    assert ref1.endswith(".1")
    assert st1 == "out_of_date"
    assert att1 is None

    # id=2 left the live selection: kept as out_of_date from its prior scope with its prior attempt intact
    ref2, st2, att2 = by_entity["docs:2"]
    assert ref2.endswith(".0")
    assert st2 == "out_of_date"
    assert att2 == "done"

    # Now refresh id=1, include id=3 in active_docs, refresh again, then drop id=3 from active_docs
    # so branch 1 (in-scope done) and branch 2 (left-scope out_of_date) appear together in one query.
    b.refresh("desk.signals")
    b.save_view("active_docs", "SELECT * FROM docs WHERE id IN (1, 3)")
    b.refresh("desk.signals")
    b.save_view("active_docs", "SELECT * FROM docs WHERE id = 1")
    mixed = {u.rsplit(".", 1)[0]: st for u, st in b.sql("SELECT unit_ref, state FROM desk.signals_status").fetchall()}
    assert mixed == {"docs:1": "done", "docs:3": "out_of_date"}
