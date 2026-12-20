"""SQL dependencies from DuckDB's binder: qualified names, CTE scope, JOIN USING, project reads as DAG edges,
and scope keys from `json_serialize_sql` that ignore whitespace."""
import pr3_fakes as fakes
import pytest
from conftest import make_pdf
from pr3_fakes import counts

import laceleaf


@pytest.fixture
def pdfs(b, tmp_path):
    for name in ("a", "b"):
        make_pdf(tmp_path / f"{name}.pdf", 2)
    b.add_files("files", [tmp_path / "a.pdf", tmp_path / "b.pdf"])
    fakes.CALLS.clear()
    return tmp_path


@pytest.fixture
def tables(b):
    b.add_table("src", [{"id": 1}], key="id")
    b.add_table("aux", [{"id": 2}], key="id")


def _view_deps(b, name):
    with b.core.catalog.read() as rev:
        return set(rev.relations[name].dependencies)


def _assert_protected(b, *names):
    for name in names:
        with pytest.raises(laceleaf.LaceleafError) as exc:
            b.drop(name)
        assert exc.value.code == "has_dependents"


def _key(sql):
    from laceleaf.storage.sqldeps import normalized_sql_key

    return normalized_sql_key(sql)


# ---- the extractor -----------------------------------------------------------------------------------------

def test_recursive_cte_anchor_can_reference_a_table_of_the_same_name():
    from laceleaf.storage.sqldeps import sql_relation_refs

    sql = "WITH RECURSIVE items AS (FROM items UNION ALL FROM items WHERE FALSE) FROM items"
    assert sql_relation_refs(sql) == (("", "", "items"),)


def test_a_cte_shadows_names_only_inside_its_own_query(b, tables):
    sql = "SELECT * FROM src WHERE EXISTS (WITH src AS (SELECT * FROM aux) SELECT * FROM src)"
    b.save_view("v", sql)
    assert _view_deps(b, "v") == {"src", "aux"}
    _assert_protected(b, "src", "aux")


def test_qualified_names_keep_their_schema(b, pdfs):
    b.project("alice").define("names", fakes.count_pages, over="files")
    b.project("carol").define("names", fakes.count_pages, over="SELECT * FROM files")
    sql = ("SELECT * FROM alice.names a JOIN main.files f ON true "
           "WHERE a.unit_ref IN (SELECT unit_ref FROM carol.names)")
    b.save_view("v", sql)
    assert _view_deps(b, "v") == {"alice.names", "files", "carol.names"}
    _assert_protected(b, "files")
    b.define("downstream", fakes.summarize(model="m", field="pages"), over=sql)
    assert counts(b.plan("downstream")).splitlines() == [
        "alice.names: 2 to run", "carol.names: 2 to run", "downstream: pending alice.names",
    ]


def test_whitespace_does_not_change_the_sql_key():
    one = _key("SELECT * FROM t WHERE x = 1")
    assert _key("SELECT *  FROM t WHERE x = 1") == one
    assert _key("SELECT *\nFROM\n  t\nWHERE x = 1") == one
    assert _key("SELECT * FROM t WHERE x = 2") != one
    assert _key("SELECT * FROM u WHERE x = 1") != one


# ---- a recipe that reads another project depends on it -------------------------------------------------------

def test_reading_another_project_is_a_tracked_dependency(b, pdfs):
    alice, bob = b.project("alice"), b.project("bob")
    alice.define("names", fakes.count_pages, over="files")
    bob.define("caps", fakes.summarize(model="m", field="pages"), over="SELECT * FROM alice.names")
    assert counts(b.plan("bob.caps")).splitlines() == ["alice.names: 2 to run", "bob.caps: pending alice.names"]
    b.refresh("bob.caps")
    assert fakes.CALLS == {"count_pages": 2, "m": 2}
    make_pdf(pdfs / "c.pdf", 1)
    b.add_files("files", pdfs / "c.pdf")
    fakes.CALLS.clear()
    assert counts(b.plan()).splitlines() == ["alice.names: 1 to run, 2 reused", "bob.caps: pending alice.names"]
    b.refresh("bob.caps")
    assert fakes.CALLS == {"count_pages": 1, "m": 1}
    assert counts(b.plan("bob.caps")).splitlines() == ["alice.names: 3 reused", "bob.caps: 3 reused"]
    assert b.sql("SELECT count(*) FROM bob.caps").fetchone() == (3,)


def test_two_projects_with_the_same_short_name_stay_apart(b, pdfs):
    alice, carol, bob = b.project("alice"), b.project("carol"), b.project("bob")
    alice.define("names", fakes.count_pages, over="SELECT * FROM files WHERE file = 'a.pdf'")
    carol.define("names", fakes.count_pages, over="files")
    bob.define("caps", fakes.summarize(model="m", field="pages"), over="SELECT * FROM carol.names")
    b.refresh()
    make_pdf(pdfs / "c.pdf", 1)
    b.add_files("files", pdfs / "c.pdf")
    assert counts(b.plan("bob.caps")).splitlines() == ["carol.names: 1 to run, 2 reused", "bob.caps: pending carol.names"]
    assert "alice.names" not in b.plan("bob.caps")


def test_a_schema_that_is_no_project_is_refused(b, pdfs):
    with pytest.raises(laceleaf.LaceleafError) as exc:
        b.define("caps", fakes.count_pages, over="SELECT * FROM nobody.names")
    assert exc.value.code == "unknown_name" and "nobody.names" in str(exc.value)
    b.define("all", fakes.count_pages, over="SELECT * FROM main.files")   # main is the root project
    b.refresh("all")
    assert fakes.CALLS == {"count_pages": 2}


def test_a_shadowing_cte_in_a_recipe_is_no_dependency(b, pdfs):
    b.define("names", fakes.count_pages, over="files")
    b.define("own", fakes.count_pages, over="WITH names AS (SELECT * FROM files) SELECT unit_ref FROM names")
    assert counts(b.plan("own")) == "own: 2 to run"   # it does not wait for the root recipe `names`


# ---- only what the query reads counts ----------------------------------------------------------------------

def test_a_cte_counts_only_when_the_query_reads_it(b, tables):
    b.save_view("v_dead", "WITH dead AS (SELECT * FROM unused) SELECT * FROM src")
    chained = "WITH a AS (SELECT * FROM aux), b AS (SELECT * FROM a) SELECT * FROM {}"
    b.save_view("v_chain_b", chained.format("b"))
    b.save_view("v_chain_src", chained.format("src"))
    assert _view_deps(b, "v_dead") == {"src"}
    assert _view_deps(b, "v_chain_b") == {"aux"}   # a is read only through b
    assert _view_deps(b, "v_chain_src") == {"src"}
    b.drop_view("v_chain_b")
    b.drop("aux")   # unused CTEs in v_chain_src do not block dropping aux
    _assert_protected(b, "src")


def test_query_and_query_table_read_their_tables(b, tables):
    b.save_view("v_qt", "SELECT * FROM query_table('src')")
    b.save_view("v_q", "SELECT * FROM query('WITH s AS (FROM aux) FROM src, s')")
    assert _view_deps(b, "v_qt") == {"src"}
    assert _view_deps(b, "v_q") == {"src", "aux"}
    _assert_protected(b, "src", "aux")
    b.drop_view("v_q")
    b.drop("aux")


@pytest.mark.parametrize("over", ["SELECT * FROM query_table('upstream')", "SELECT * FROM query('FROM upstream')"])
def test_a_recipe_over_query_or_query_table_waits_for_its_upstream(b, pdfs, over):
    b.define("upstream", fakes.count_pages, over="files")
    b.define("nextstep", fakes.summarize(model="m", field="pages"), over=over)
    assert counts(b.plan("nextstep")).splitlines() == ["upstream: 2 to run", "nextstep: pending upstream"]
    b.refresh("nextstep")
    assert fakes.CALLS == {"count_pages": 2, "m": 2}


def test_query_and_query_table_see_the_enclosing_ctes(b, tables):
    b.save_view("v_qt", "WITH x AS (SELECT 7 AS n) SELECT * FROM query_table('x')")
    b.save_view("v_q", "WITH x AS (SELECT 7 AS n) SELECT * FROM query('FROM x')")
    b.save_view("v_aux", "WITH x AS (SELECT * FROM aux) SELECT * FROM query('FROM x')")
    assert _view_deps(b, "v_qt") == set()
    assert _view_deps(b, "v_q") == set()
    assert _view_deps(b, "v_aux") == {"aux"}
    b.drop("src")
    _assert_protected(b, "aux")


# ---- cases DuckDB's binder decides --------------------------------------------------------------------------

@pytest.mark.parametrize("sql", [
    "WITH RECURSIVE src AS (SELECT id FROM src UNION ALL SELECT id FROM src WHERE false) SELECT * FROM src",
    "SELECT * FROM query_table('main.\"src\"')",
    "SELECT * FROM query_table('src', true)",
    "WITH unused AS (FROM query('invalid sql!')) FROM src",
])
def test_views_record_what_duckdb_binds(b, sql):
    b.add_table("src", [{"id": 1}], key="id")
    b.save_view("v", sql)
    assert _view_deps(b, "v") == {"src"}
    _assert_protected(b, "src")


# ---- the declared catalog: every recipe output, resolved as the consumer sees it ----------------------------

def test_a_cold_join_using_plans_both_upstreams(b, pdfs):
    b.project("alice").define("names", fakes.count_pages, over="files")
    b.project("carol").define("names", fakes.count_pages, over="SELECT * FROM files")
    desk = b.project("desk")
    desk.define("joined", fakes.summarize(model="m", field="pages"),
                over="SELECT a.* FROM alice.names a JOIN carol.names c USING (input_unit_ref)")
    assert counts(b.plan("desk.joined")).splitlines() == [
        "alice.names: 2 to run", "carol.names: 2 to run", "desk.joined: pending alice.names"]
    assert fakes.CALLS == {}


def test_comments_and_string_literals_name_no_dependency(b, pdfs):
    b.define("costly", fakes.read_text, over="files")
    b.define("audit", fakes.count_pages, over="SELECT * FROM files WHERE file <> 'costly' -- costly")
    assert list(b.plan("audit")) == ["audit"]
    b.define("gated", fakes.count_pages, over="files",
             where="unit_ref IN (SELECT file_ref(input_unit_ref) FROM costly) -- only what costly saw")
    assert list(b.plan("gated")) == ["costly", "gated"]
    b.refresh("gated")
    assert fakes.CALLS == {"read_text": 2, "count_pages": 2}


# ---- status and evidence views, names shadowed by a project, and edits to the SQL text ------------------------

def test_a_recipe_that_reads_status_or_evidence_waits_for_the_recipe_they_belong_to(b, pdfs):
    alice, desk = b.project("alice"), b.project("desk")
    alice.define("names", fakes.count_pages, over="files")
    files_in = "SELECT * FROM files WHERE unit_ref IN "
    desk.define("done", fakes.count_pages, over=files_in + "(SELECT unit_ref FROM alice.names_status WHERE state = 'done')")
    desk.define("cited", fakes.count_pages, over=files_in + "(SELECT result_ref FROM alice.names_evidence)")
    for name in ("desk.done", "desk.cited"):
        assert counts(b.plan(name)).splitlines() == ["alice.names: 2 to run", f"{name}: pending alice.names"]
    b.refresh("desk.done")
    assert fakes.CALLS == {"count_pages": 4}
    assert b.sql("SELECT count(*) FROM desk.done").fetchone() == (2,)
    assert list(b.plan("desk.cited")) == ["alice.names", "desk.cited"]


def test_a_table_whose_name_only_ends_in_status_is_read_as_itself(b, pdfs):
    b.add_table("foo_status", [{"id": 1, "name": "x"}], key="id")
    b.define("x", fakes.summarize(model="m", field="name"), over="SELECT * FROM foo_status")
    assert counts(b.plan("x")) == "x: 1 to run"
    b.refresh("x")
    assert b.sql("SELECT summary FROM x").fetchall() == [("x",)]


def test_a_whitespace_edit_of_the_sql_reuses_the_rows_and_keeps_one_scope(b, pdfs):
    b.add_table("assignment", [{"id": 1, "file": "a.pdf"}, {"id": 2, "file": "b.pdf"}], key="id")
    b.save_view("assigned", "SELECT f.* FROM files f JOIN assignment a USING (file)")
    one, two = "SELECT * FROM assigned", "SELECT *\n  FROM  assigned"
    assert b.run(fakes.count_pages, over=one, into="pc").summary.processed == 2
    again = b.run(fakes.count_pages, over=two, into="pc").summary
    assert (again.processed, again.reused) == (0, 2)
    b.add_table("assignment", [{"id": 1, "file": "a.pdf"}], key="id", mode="replace")
    plan = b.plan(fakes.count_pages, over=two, into="pc")
    assert (plan.to_run, plan.reused, plan.to_remove) == (0, 1, 1)
    b.run(fakes.count_pages, over=two, into="pc")
    a_ref, = b.sql("SELECT unit_ref FROM files WHERE file = 'a.pdf'").fetchone()
    assert b.sql("SELECT unit_ref, state FROM pc_status").fetchall() == [(a_ref, "done")]   # no second scope holds b.pdf


def test_a_name_reads_the_projects_own_stage_and_main_names_the_root_one(b, pdfs):
    b.define("labels", fakes.count_pages, over="files")
    desk, plain = b.project("desk"), b.project("plain")
    desk.define("labels", fakes.count_pages, over="SELECT * FROM files WHERE false")
    join = "SELECT a.* FROM {0} a JOIN {0} b USING (input_unit_ref)"
    for project, over, upstream in (
        (desk, "SELECT * FROM main.labels", "labels"), (desk, join.format("main.labels"), "labels"),
        (desk, join.format("labels"), "desk.labels"), (plain, "SELECT * FROM labels", "labels"),
    ):
        project.define("other", fakes.summarize(model="m", field="pages"), over=over)
        assert list(b.plan(f"{project.name}.other")) == [upstream, f"{project.name}.other"], over
    assert counts(b.plan("plain.other")).splitlines() == ["labels: 2 to run", "plain.other: pending labels"]


def test_a_pinned_inherited_stage_and_its_parents_explicit_name_part_ways(b, pdfs):
    news = b.project("news")
    news.define("labels", fakes.count_pages, over="files")
    desk = news.project("desk")
    desk.define("bare", fakes.summarize(model="m", field="pages"), over="SELECT * FROM labels")
    desk.define("explicit", fakes.summarize(model="m", field="pages"), over="SELECT * FROM news.labels")
    plan = b.plan("news.desk.bare", "news.desk.explicit")
    assert plan["news.desk.bare"].pending == plan["news.desk.explicit"].pending == "news.labels"
    pinned = desk.default("labels")
    news.define("labels", fakes.count_pages, over="SELECT * FROM files WHERE file = 'a.pdf'")
    assert desk.default("labels") == pinned != news.default("labels")
    plan = b.plan("news.desk.bare", "news.desk.explicit")
    assert plan["news.desk.labels"].layer == pinned and plan["news.labels"].layer == news.default("labels")
    assert (plan["news.desk.bare"].pending, plan["news.desk.explicit"].pending) == ("news.desk.labels", "news.labels")
