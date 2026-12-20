"""Recipes and projects: declaring, naming, inspecting, binding, stage order, refreshing and reading by handle."""
import json
from collections import Counter

import pr3_fakes as fakes
import pytest
from conftest import make_pdf
from pr3_fakes import counts, in_new_process

import laceleaf
from laceleaf import cli


def head(b) -> int:
    """The catalog revision: it stays put when nothing is written."""
    return b.catalog.head_revision()


def local(name: str, column: str = "v"):
    """A tool made in a function: it has no import path, so a reopened bucket reports needs_tool for it."""
    @laceleaf.tool(columns={column: str}, name=name)
    def run(row):
        return {column: "x"}
    return run


@pytest.fixture
def docs(b):
    b.add_table("docs", [{"id": 1, "text": "one"}, {"id": 2, "text": "two"}], key="id")
    b.add_table("picks", [{"id": 2}], key="id")
    fakes.CALLS.clear()
    return b


@pytest.fixture
def pdfs(b, tmp_path):
    for name in ("a", "b"):
        make_pdf(tmp_path / f"{name}.pdf", 2)
    b.add_files("files", [tmp_path / "a.pdf", tmp_path / "b.pdf"])
    b.format_views()
    fakes.CALLS.clear()
    return tmp_path

# ---- declaring ----------------------------------------------------------------------------------------------

def test_a_chunks_declaration_keeps_its_where_and_the_tables_it_reads(docs):
    b = docs
    assert b.define("picked", laceleaf.text_chunks,
                    over=b.chunks("docs", chars=10, where="id IN (SELECT id FROM picks)")) == "picked"
    over = b.recipe("picked")["over"]
    assert (over["split"], over["source"], over["where"]) == ("chunks", "docs", "id IN (SELECT id FROM picks)")
    path = b.path
    b.close()
    with laceleaf.open(path) as again:
        assert again.recipe("picked")["over"] == over


def test_the_where_subquery_of_a_declaration_orders_its_recipe_after_the_stage_it_reads(docs):
    b = docs
    b.define("chosen", local("chosen", "id"), over="docs")
    b.define("picked", laceleaf.text_chunks, over=b.chunks("docs", chars=10, where="CAST(id AS VARCHAR) IN (SELECT id FROM chosen)"))
    b.close()
    with laceleaf.open(b.path) as again:
        plan = again.plan("picked")
        assert list(plan) == ["chosen", "picked"]
        assert plan["chosen"].needs_tool and plan["picked"].state == "pending"


def test_define_returns_the_target_and_inspect_round_trips(docs):
    b = docs
    alice = b.project("alice")
    assert alice.define("short", fakes.summarize(model="m"), over="docs", where="id > 0 -- all of them") == "alice.short"
    rec = b.recipe("alice.short")
    assert (rec["tool"], rec["over"], rec["where"], rec["using"], rec["reference"], rec["parallel"]) == (
        "summarize", 'SELECT * FROM "docs"', "id > 0 -- all of them", [], {}, 1)
    for read in (b.recipe, b.plan):
        with pytest.raises(laceleaf.LaceleafError) as exc:
            read("alice.missing")
        assert exc.value.code == "unknown_name"
    with pytest.raises(laceleaf.LaceleafError):
        b.plan(fakes.count_pages)   # a recipe name needs no over=, a tool does


def test_an_identical_define_writes_nothing_and_a_changed_one_replaces(docs):
    b = docs
    b.define("short", fakes.summarize(model="m"), over="docs")
    before = head(b)
    b.define("short", fakes.summarize(model="m"), over="docs")
    assert head(b) == before
    b.define("short", fakes.summarize(model="m2"), over="docs")
    assert head(b) > before and b.recipe("short")["tool"] == "summarize"


def test_a_changed_splitter_declaration_replaces_and_an_identical_one_writes_nothing(b, pdfs):
    b.define("clipped", fakes.count_pages, over=b.clips("files", seconds=10))
    before = head(b)
    b.define("clipped", fakes.count_pages, over=b.clips("files", seconds=10))
    assert head(b) == before
    b.define("clipped", fakes.count_pages, over=b.clips("files", seconds=20))
    assert head(b) > before
    assert b.recipe("clipped")["over"] == {"split": "clips", "seconds": 20.0, "source": "files"}
    b.define("clipped", fakes.count_pages, over=b.pages("files"))
    assert b.recipe("clipped")["over"] == {"split": "pages", "source": "files"}


def test_a_declared_stage_is_an_empty_layer_with_its_columns_before_refresh(docs):
    b = docs
    alice = b.project("alice")
    alice.define("short", fakes.summarize(model="m"), over="docs")
    b.define("root_short", fakes.summarize(model="m"), over="docs")
    assert {"alice.short", "root_short"} <= set(b.names("layer"))
    for rel in (b["alice.short"], alice["short"], b["root_short"]):
        assert rel.fetchall() == [] and "summary" in rel.columns
    assert b.sql("SELECT count(*) FROM alice.short").fetchone() == (0,)
    assert alice.sql("SELECT count(*) FROM short").fetchone() == (0,)
    assert b.sql("SELECT * FROM alice.short_status").columns[:2] == ["unit_ref", "state"]
    assert b.sql("SELECT * FROM root_short_evidence").columns == ["result_ref", "label", "cite"]
    assert set(b.names()) == {"docs", "picks", "alice.short", "root_short"}


def test_sql_reads_bind_in_the_project_and_refuse_unknown_names(docs):
    b = docs
    with pytest.raises(laceleaf.LaceleafError) as exc:
        b.define("x", fakes.summarize(model="m"), over="SELECT * FROM nowhere")
    assert exc.value.code == "unknown_name"
    with pytest.raises(laceleaf.LaceleafError) as exc:
        b.define("x", fakes.summarize(model="m"), over="docs", where="nonsense_column = 1")
    assert exc.value.code in ("invalid_sql", "unknown_name")
    with pytest.raises(laceleaf.LaceleafError) as exc:
        b.define("x", fakes.summarize(model="m"), over="DELETE FROM docs")
    assert exc.value.code in ("read_only", "invalid_sql")
    for over in (b["docs"].filter("id = 1"), b.chunks("docs", chars=10).filter("char_start = 0")):
        with pytest.raises(laceleaf.LaceleafError) as exc:
            b.define("x", fakes.summarize(model="m"), over=over)
        assert exc.value.code == "invalid_argument" and "where=" in str(exc.value)
    assert "x" not in b.names()
    b.define("x", fakes.summarize(model="m"), over="docs", where="text <> 'unnamed_relation_deadbeef'")
    assert counts(b.plan("x")) == "x: 2 to run"   # a literal that looks like DuckDB's name for a filtered relation


def test_a_recipe_declared_before_its_files_picks_them_up_here_and_in_a_new_process(b, tmp_path):
    (tmp_path / "n.txt").write_text("a note")
    b.add_files("files", tmp_path / "n.txt")
    b.format_views()
    fakes.CALLS.clear()
    alice = b.project("alice")
    with pytest.raises(laceleaf.LaceleafError) as exc:
        alice.define("ocr", fakes.ocr(engine="surya"), over=b.pages(b["pdfs"].filter("page_count > 0")))
    assert exc.value.code == "invalid_argument" and "where=" in str(exc.value)
    alice.define("ocr", fakes.ocr(engine="surya"), over=b.pages("pdfs"), where="page = 1 -- the cover")
    make_pdf(tmp_path / "A.pdf", 2)
    b.add_files("files", tmp_path / "A.pdf")   # the first PDF
    assert counts(b.plan("alice.ocr")) == "alice.ocr: 1 to run"
    b.refresh()
    b.close()
    make_pdf(tmp_path / "B.pdf", 2)
    out = in_new_process(f"""
        import json, laceleaf, pr3_fakes as fakes
        with laceleaf.open({str(b.path)!r}) as b:
            b.add_files("files", {str(tmp_path / 'B.pdf')!r})
            plan = fakes.counts(b.plan())
            rows = len(b.refresh()["alice.ocr"].fetchall())
            print(json.dumps({{"plan": plan, "rows": rows, "calls": dict(fakes.CALLS)}}))
    """)
    assert out == {"plan": "alice.ocr: 1 to run, 1 reused", "rows": 2, "calls": {"surya": 1}}


def test_recipes_that_read_each_other_are_refused(docs):
    b = docs
    b.define("a", local("a"), over="docs")
    b.define("b", local("b"), over="SELECT * FROM a")
    with pytest.raises(laceleaf.LaceleafError) as exc:
        b.define("a", local("a"), over="SELECT * FROM b")
    assert "depend on each other" in str(exc.value) or exc.value.code in ("invalid_argument", "cycle")

# ---- names --------------------------------------------------------------------------------------------------

def test_root_recipe_names_never_shadow_relations(b, pdfs):
    b.add_table("report", [{"id": 1, "marker": "manual"}], key="id")
    b.run(fakes.count_pages, over="files", into="audit")
    names, revision = b.names(), head(b)
    for name in ("report", "REPORT", "audit", "audit_status", "audit_evidence"):
        with pytest.raises(laceleaf.LaceleafError) as exc:
            b.define(name, fakes.read_text, over="files")
        assert exc.value.code == "name_collision"
    assert b.names() == names and head(b) == revision   # no recipe was saved
    assert fakes.CALLS == {"count_pages": 2}
    b.define("summary", fakes.read_text, over="files")   # the other order: the recipe first
    names, revision = b.names(), head(b)
    with pytest.raises(laceleaf.LaceleafError) as exc:
        b.add_table("summary", [{"id": 1, "marker": "manual"}], key="id")
    # add_table refuses to write rows into an existing relation that is not a keyed table, the declared recipe here
    assert exc.value.code == "policy_violation" and "'summary'" in str(exc.value)
    with pytest.raises(laceleaf.LaceleafError) as exc:
        b.save_view("Summary_Status", "SELECT 1 AS x")
    assert exc.value.code == "name_collision"
    with pytest.raises(laceleaf.LaceleafError) as exc:
        b.run(fakes.count_pages, over="files", into="summary_evidence")
    assert exc.value.code == "name_collision"
    assert fakes.CALLS == {"count_pages": 2}
    assert b.names() == names and b.names()["summary"] == "layer" and head(b) == revision
    assert b["summary"].fetchall() == []   # still the declared recipe, empty until its refresh
    rows = b.refresh("summary")["summary"]
    assert "marker" not in rows.columns and len(rows.fetchall()) == 2


def test_recipe_and_made_collection_name_collisions_are_case_insensitive(tmp_path):
    src = tmp_path / "sample.txt"
    src.write_text("hello")
    with laceleaf.open(tmp_path / "b_collisions", create=True) as b:
        files = b.add_files("files", [src])

        @laceleaf.tool(columns={"tags": laceleaf.Document})
        def split_doc(file):
            return {"tags": file.new_document(b"\x89PNG\r\n\x1a\ntag", name="tag.png")}

        # Root recipe collision message names recipe, b.plan(), and b.refresh() (case-insensitive, before and after refresh).
        b.define("counts", fakes.count_pages, over="files")
        for into_name in ("counts", "COUNTS"):
            with pytest.raises(laceleaf.LaceleafError) as exc:
                b.plan(fakes.count_pages, over="files", into=into_name)
            assert exc.value.code == "name_collision"
            assert "recipe" in str(exc.value) and 'b.plan("counts")' in str(exc.value)
            assert 'b.refresh("counts")' in str(exc.value)
        b.refresh("counts")
        with pytest.raises(laceleaf.LaceleafError) as exc_after:
            b.run(fakes.count_pages, over="files", into="counts")
        assert exc_after.value.code == "name_collision" and 'b.refresh("counts")' in str(exc_after.value)

        # Non-recipe collision says "is taken" without mentioning "recipe".
        for taken in ("files", "FILES"):
            with pytest.raises(laceleaf.LaceleafError) as exc_taken:
                b.plan(fakes.count_pages, over="files", into=taken)
            assert exc_taken.value.code == "name_collision"
            assert "recipe" not in str(exc_taken.value) and "is taken" in str(exc_taken.value)

        # Made collection first -> project recipe with same name (any case) refused; re-running owning layer succeeds.
        files.run(split_doc, into="desk", strict=True)
        assert files.plan(split_doc, into="desk").reused == 1
        for recipe_name in ("tags", "TAGS"):
            with pytest.raises(laceleaf.LaceleafError, match=f"(?i)desk.{recipe_name}") as exc_proj:
                b.project("desk").define(recipe_name, split_doc, over="files")
            assert exc_proj.value.code == "name_collision"

        # Project recipe first -> layer run/plan creating made collection with same name (any case) refused.
        b.project("news").define("tags", split_doc, over="files")
        for layer_name in ("news", "NEWS"):
            with pytest.raises(laceleaf.LaceleafError, match="news.tags") as exc_doc:
                files.plan(split_doc, into=layer_name)
            assert exc_doc.value.code == "name_collision"
            with pytest.raises(laceleaf.LaceleafError, match="news.tags") as exc_doc_run:
                files.run(split_doc, into=layer_name)
            assert exc_doc_run.value.code == "name_collision"

        # Keyed table with citation column reserves `<name>_evidence` before tool execution; plain table does not.
        calls: list[str] = []

        @laceleaf.tool(columns={"seen": str})
        def read_name(file):
            calls.append(file.file)
            return {"seen": file.file}

        file_cite = b.cite(files.rows()[0]["unit_ref"])
        b.add_table("items", [{"id": 1, "cite": file_cite}], key="id", types={"cite": laceleaf.Citation})
        b.add_table("plain", [{"id": 1, "label": "ok"}], key="id")
        for ev_name in ("items_evidence", "ITEMS_EVIDENCE"):
            with pytest.raises(laceleaf.LaceleafError) as exc_plan:
                files.plan(read_name, into=ev_name)
            assert exc_plan.value.code == "name_collision"
            with pytest.raises(laceleaf.LaceleafError) as exc_run:
                files.run(read_name, into=ev_name)
            assert exc_run.value.code == "name_collision"
        assert calls == []
        assert files.plan(read_name, into="plain_evidence").to_run == 1
        files.run(read_name, into="plain_evidence", strict=True)
        assert calls == ["sample.txt"]


def test_shared_and_redefined_recipe_names(b, capsys):
    t = b.add_table("items", [{"id": 1}], key="id")

    @laceleaf.tool(columns={"value": int})
    def lookup(row, multiplier=1):
        return {"value": row["id"] * multiplier}

    literal = "items_deadbeef"
    t.run(lookup, into=literal)
    left = b.project("left_project")
    right = b.project("right_project")
    for project in (left, right):
        project.define("tags", lookup, over="items")
    b.define("root_tags", lookup, over="items")
    expected = {literal, "root_tags", "left_project.tags", "right_project.tags"}
    assert set(b.names("layer")) == expected
    b.refresh()
    assert left.default("tags") == right.default("tags")
    left.define("tags", lookup(multiplier=2), over="items")
    b.refresh()
    assert left.default("tags") != right.default("tags")
    assert set(b.names("layer")) == expected
    assert b.names() == {"items": "table", **dict.fromkeys(expected, "layer")}
    assert left["tags"].project("value").fetchone() == (2,)
    assert cli.main(["status", str(b.path)]) == 0
    output = capsys.readouterr().out
    assert "left_project.tags: 1 results" in output and right.default("tags") not in output


def test_listed_names_work_in_queries_and_as_file_inputs(b, tmp_path, capsys):
    b.add_files("files", [make_pdf(tmp_path / "packet.pdf", ["hello"])])

    @laceleaf.tool(columns={"doc": laceleaf.Document})
    def split(file):
        return {"doc": file.pages(1, 1)}

    @laceleaf.tool(columns={"seen": str})
    def read_file(file):
        return {"seen": file.file}

    parent = b.project("left")
    child = parent.project("housing")
    parent.define("parts", split, over="files")
    b.define("root_parts", split, over="files")

    @laceleaf.tool(columns={"value": int})
    def count_row(row):
        return {"value": 1}

    # In SQL a project recipe is spelled schema-qualified, "left"."parts"; the whole dotted name is not a view.
    b.define("stage_read", count_row, over='SELECT unit_ref FROM "left"."parts"')
    child.define("local", split, over="files")
    b.define("nested_read", count_row, over="left.housing.local")
    b.refresh()
    assert b["stage_read"].project("value").fetchall() == [(1,)]
    assert b.run(count_row, over="left.housing.local").rows[0]["value"] == 1
    projects = {"left", "left.housing"}
    for name in b.names():
        path, _, short = name.rpartition(".")
        if path in projects:
            # A project's recipes by short name through its handle: the nested left.housing has no bucket-level
            # spelling, and "left"."parts" is the bucket-level spelling of left.parts.
            assert b[name].fetchall() == b.project(path).sql(f'SELECT * FROM "{short}"').fetchall()
            if path == "left":
                assert b[name].fetchall() == b.sql(f'SELECT * FROM "left"."{short}"').fetchall()
        else:
            assert b[name].fetchall() == b.sql(f'SELECT * FROM "{name}"').fetchall()
    assert "left.housing.parts" in b.names("layer")
    collections = set(b.names("collection")) - {"files"}
    assert collections
    for collection in collections:
        assert len(b.pages(collection)) == 1
        file, ref = b[collection].project("file, unit_ref").fetchone()
        assert b.file_path(collection, file) == b.file_path(ref)
        assert b.run(read_file, over=collection).rows[0]["seen"] == file

    @laceleaf.tool(columns={"number": int})
    def page_number(page):
        return {"number": page.number}

    child.define("doc_read", read_file, over=collection)   # a collection name with a dot, as files and as pages
    b.define("doc_pages", page_number, over=b.pages(collection))
    b.refresh("left.housing.doc_read", "doc_pages")
    assert b["left.housing.doc_read"].project("seen").fetchall() == [(file,)]
    assert b["doc_pages"].project("number").fetchall() == [(1,)]
    b.save_view("saved_root", 'SELECT value FROM "stage_read"')
    b.save_view("saved_project", 'SELECT doc FROM "left"."parts"')   # left.housing.parts is left.parts inherited
    with laceleaf.open(b.path) as reopened:
        assert reopened["saved_root"].fetchall() == [(1,)]
        assert reopened["saved_project"].fetchall() == b["left.housing.parts"].project("doc").fetchall()
        for name in ("stage_read", "nested_read"):
            assert reopened[name].project("value").fetchall() == [(1,)]
    assert cli.main(["status", str(b.path)]) == 0
    out = capsys.readouterr().out
    assert "[broken" not in out
    assert f"  {collection}: 1 files" in out and "  doc_pages: 1 results (done: 1)" in out
    assert "  left.housing.doc_read: 1 results (done: 1)" in out


def test_child_identity_is_scoped_by_parent(b):
    alice, bob = b.project("alice"), b.project("bob")
    a_housing, b_housing = alice.project("housing"), bob.project("housing")
    assert (a_housing.name, b_housing.name) == ("alice.housing", "bob.housing")
    physical = "SELECT schema_name FROM information_schema.schemata WHERE schema_name LIKE '%housing' ORDER BY 1"
    assert b.sql(physical).fetchall() == [("alice__housing",), ("bob__housing",)]   # the schemas DuckDB holds
    assert a_housing.parent is not None and a_housing.parent.name == "alice"
    assert b.project("housing", parent=alice).name == "alice.housing"   # the same call, the same project
    assert b.project("housing", parent="bob").name == "bob.housing"
    assert b.project("housing").parent is None   # a top-level one is a third namespace, nobody is reparented
    assert alice.project("housing").parent.name == "alice"
    with pytest.raises(laceleaf.LaceleafError):
        b.project("a__b")   # '__' is not part of a project name

# ---- stage order, identity and pinning ----------------------------------------------------------------------

def test_stage_order_follows_using_reference_and_sql_reads_across_a_reopen(docs):
    b = docs
    b.define("up", local("up"), over="docs")
    b.define("mid", fakes.summarize(model="m", field="v"), over="SELECT * FROM up")
    b.define("side", local("side"), over="docs", using="up")
    b.define("down", local("down"), over="docs", where="id IN (SELECT 1 FROM mid)", reference="side")
    b.define("other", local("other"), over="docs")
    b.close()
    with laceleaf.open(b.path) as again:
        plan = again.plan("down")
        assert list(plan) == ["up", "side", "mid", "down"]   # using and reference first, then what the SQL reads
        assert [plan[s].state for s in plan] == ["needs_tool", "needs_tool", "pending", "needs_tool"]
        assert str(plan).splitlines()[2] == "mid: pending up"
        with pytest.raises(laceleaf.LaceleafError) as exc:
            again.refresh("down")
        assert exc.value.code == "needs_tool"


def test_free_plan_pending_across_hops_and_targeted_refresh(b, pdfs):
    b.define("ocr", fakes.ocr(engine="surya"), over=b.pages("pdfs"))
    b.define("summaries", fakes.summarize(model="m1"), over="ocr")
    b.define("shorts", fakes.summarize(model="m2", field="summary"), over="summaries")
    b.define("audit", fakes.count_pages, over="files")
    assert counts(b.plan("shorts")).splitlines() == ["ocr: 4 to run", "summaries: pending ocr", "shorts: pending summaries"]
    b.refresh("shorts")
    assert fakes.CALLS == {"surya": 4, "m1": 4, "m2": 4}
    make_pdf(pdfs / "c.pdf", 1)
    b.add_files("files", pdfs / "c.pdf")
    fakes.CALLS.clear()
    plan = b.plan("shorts")
    assert counts(plan).splitlines() == ["ocr: 1 to run, 4 reused", "summaries: pending ocr", "shorts: pending summaries"]
    assert "audit" not in plan and sum(fakes.CALLS.values()) == 0
    b.refresh("shorts")
    assert fakes.CALLS == {"surya": 1, "m1": 1, "m2": 1}   # audit was not asked for, so it did not run
    assert counts(b.plan("shorts")).splitlines() == ["ocr: 5 reused", "summaries: 5 reused", "shorts: 5 reused"]


def test_a_child_reads_its_parents_binding_until_its_first_define_pins_it(docs):
    b = docs
    newsroom = b.project("newsroom")
    proj = newsroom.project("proj")
    newsroom.define("short", fakes.summarize(model="v1"), over="docs")
    first = proj.default("short")
    before = head(b)
    assert first == newsroom.default("short") and head(b) == before   # a read pins nothing
    proj.define("longer", fakes.summarize(model="m", field="summary"), over="SELECT * FROM short")
    newsroom.define("short", fakes.summarize(model="v2"), over="docs")
    assert newsroom.default("short") != first and proj.default("short") == first
    assert newsroom.project("later").default("short") == newsroom.default("short")
    b.close()
    with laceleaf.open(b.path) as again:
        proj = again.project("newsroom").project("proj")
        assert proj.default("short") == first and proj.parent.name == "newsroom"


def test_the_first_refresh_of_an_inherited_stage_pins_it(docs):
    b = docs
    newsroom = b.project("newsroom")
    direct, idle = newsroom.project("direct"), newsroom.project("idle")
    newsroom.define("short", fakes.summarize(model="v1"), over="docs")
    assert counts(b.plan("newsroom.direct.short")) == "newsroom.short: 2 to run"
    b.refresh("newsroom.direct.short")
    first = direct.default("short")
    newsroom.define("short", fakes.summarize(model="v2"), over="docs")
    assert direct.default("short") == first
    assert counts(b.plan("newsroom.direct.short")) == "newsroom.direct.short: 2 reused"
    assert idle.default("short") == newsroom.default("short") != first   # never refreshed: follows its parent
    b.refresh("newsroom.direct.short")
    assert fakes.CALLS == {"v1": 2}


def test_the_same_recipe_in_two_unscoped_projects_shares_one_layer(docs):
    b = docs
    one, two = b.project("one"), b.project("two")
    one.define("short", fakes.summarize(model="m"), over="docs")
    two.define("short", fakes.summarize(model="m"), over="docs")
    assert one.default("short") == two.default("short")
    two.define("short", fakes.summarize(model="m2"), over="docs")
    assert one.default("short") != two.default("short")


def test_two_projects_whose_tools_differ_only_in_code_get_their_own_rows(docs):
    @laceleaf.tool(columns={"v": str}, name="label")
    def other(row):
        return {"v": "y"}

    b = docs
    b.project("one").define("label", local("label"), over="docs")   # the same name and settings
    b.project("two").define("label", other, over="docs")
    b.refresh()
    assert b.sql("SELECT DISTINCT one.label.v, two.label.v FROM one.label, two.label").fetchall() == [("x", "y")]


def test_recipe_identity_includes_the_resolved_dependency_layers(b, pdfs):
    b.add_table("reports", [{"id": 1, "text": "a table report"}], key="id")
    a, z = b.project("a"), b.project("z")
    a.define("reports", fakes.read_text, over="files")
    a.define("index", fakes.summarize(model="s"), over="SELECT * FROM reports")
    a_layer = a.default("index")
    z.define("index", fakes.summarize(model="s"), over="SELECT * FROM reports")   # z has no reports recipe
    assert z.default("index") != a_layer and a.default("index") == a_layer
    b.refresh("a.index", "z.index")
    assert len(b.sql("SELECT * FROM a.index").fetchall()) == 2
    assert b.sql("SELECT summary FROM z.index").fetchall() == [("a table repo",)]


@pytest.mark.parametrize("first", ["a", "c"])
def test_a_plan_counts_each_targets_own_selection_on_a_shared_layer(b, pdfs, first):
    a = b.project("a", files="SELECT 'a.pdf' AS file")
    c = b.project("c", files="SELECT 'b.pdf' AS file")
    a.define("stuff", fakes.read_text, over="files")
    c.define("stuff", fakes.read_text, over="files")
    assert a.default("stuff") == c.default("stuff")
    b.refresh("a.stuff")
    order = ["a.stuff", "c.stuff"] if first == "a" else ["c.stuff", "a.stuff"]
    plan = b.plan(*order)
    assert list(plan) == order
    assert (plan["a.stuff"].to_run, plan["a.stuff"].reused) == (0, 1)
    assert (plan["c.stuff"].to_run, plan["c.stuff"].reused) == (1, 0)
    b.refresh(*order)
    assert fakes.CALLS == {"read_text": 2}
    assert all(s.to_run == 0 and s.reused == 1 for s in b.plan(*order).values())


def test_partially_overlapping_projects_share_pending_work(b, pdfs):
    a = b.project("a", files="SELECT 'a.pdf' AS file")
    c = b.project("c", files="SELECT 'a.pdf' AS file UNION ALL SELECT 'b.pdf' AS file")
    for project in (a, c):
        project.define("stuff", fakes.read_text, over="files")
    plan = b.plan("a.stuff", "c.stuff")
    assert plan["a.stuff"].to_run == 1
    assert (plan["c.stuff"].to_run, plan["c.stuff"].reused, plan["c.stuff"].rerun) == (1, 1, {})


def test_a_project_handle_lists_and_plans_its_own_recipes_by_short_name(docs):
    b = docs
    alice = b.project("alice")
    alice.define("up", local("up"), over="docs")
    alice.project("housing").define("down", local("down"), over="SELECT * FROM up")
    b.project("empty")
    b.close()
    with laceleaf.open(b.path) as again:
        housing = again.project("alice").project("housing")
        assert list(housing.plan("down")) == ["alice.up", "alice.housing.down"]
        assert list(housing.plan()) == ["alice.up", "alice.housing.down"]
        empty = again.project("empty")
        assert counts(empty.plan()) == "(no recipes)" and empty.refresh() == {}

# ---- project files ------------------------------------------------------------------------------------------

def test_project_files_are_kept_and_the_same_files_write_nothing(docs):
    b = docs
    b.project("desk", files="SELECT 'a.pdf' AS file")
    before = head(b)
    b.project("desk")
    b.project("desk", files="SELECT 'a.pdf' AS file")
    assert head(b) == before
    b.project("desk", files="SELECT 'b.pdf' AS file")
    assert head(b) > before


def test_project_files_none_clears_restriction_and_inherits_parent_files(b, pdfs):
    desk = b.project("desk", files="SELECT 'a.pdf' AS file")
    desk.define("seen", fakes.count_pages, over="files")
    b.refresh("desk.seen")
    assert len(desk.sql("SELECT * FROM seen").fetchall()) == 1

    before_rev = head(b)
    assert b.project("desk").name == "desk"  # reopened without files=: unchanged, nothing written
    assert head(b) == before_rev

    b.project("desk", files=None)
    b.refresh("desk.seen")
    assert len(desk.sql("SELECT * FROM seen").fetchall()) == 2

    parent = b.project("parent", files="SELECT 'b.pdf' AS file")
    kid = parent.project("kid", files="SELECT 'a.pdf' AS file")
    kid.define("seen", fakes.count_pages, over="files")
    b.refresh("parent.kid.seen")
    assert kid.sql("SELECT count(*) FROM seen").fetchone() == (0,)  # intersection is empty

    before_kid_rev = head(b)
    parent.project("kid")
    assert head(b) == before_kid_rev

    parent.project("kid", files=None)  # kid now inherits parent's files
    b.refresh("parent.kid.seen")
    b_ref = b.sql("SELECT unit_ref FROM files WHERE file = 'b.pdf'").fetchone()[0]
    assert kid.sql("SELECT file_ref(input_unit_ref) FROM seen").fetchall() == [(b_ref,)]
    assert kid.sql("SELECT file FROM seen").fetchall() == [("b.pdf",)]


def test_project_files_narrow_sql_and_declaration_stages(docs, tmp_path):
    b = docs
    for name in ("a.txt", "b.txt"):
        (tmp_path / name).write_text(name)
    b.add_files("files", [tmp_path / "a.txt", tmp_path / "b.txt"])
    desk = b.project("desk", files="SELECT 'a.txt' AS file")
    desk.define("seen", file_name, over="files")
    desk.define("picked", chunk_text, over=b.chunks("docs", chars=10))   # table rows: no file
    out = b.refresh("desk.seen", "desk.picked")
    assert out["desk.seen"].project("summary").fetchall() == [("a.txt",)]
    assert len(out["desk.picked"].fetchall()) == 2
    wide = b.project("wide")
    wide.define("seen", file_name, over="files")
    assert wide.default("seen") == desk.default("seen")   # one layer; each project reads its own files' rows
    assert sorted(b.refresh("wide.seen")["wide.seen"].project("summary").fetchall()) == [("a.txt",), ("b.txt",)]
    assert b["desk.seen"].project("summary").fetchall() == [("a.txt",)]


def test_project_files_hold_over_an_ordinary_layer_of_the_whole_newsroom(b, tmp_path):
    fakes.CALLS.clear()
    make_pdf(tmp_path / "A.pdf", ["alpha memo text"])
    make_pdf(tmp_path / "B.pdf", ["bravo private text"])
    b.add_files("files", [tmp_path / "A.pdf", tmp_path / "B.pdf"])
    b.run(fakes.read_text, over="files", into="raw")   # computed over every file, outside any namespace
    proj = b.project("proj", files="SELECT 'A.pdf' AS file")
    proj.define("pieces", laceleaf.text_chunks, over=b.chunks("raw", chars=1000))
    proj.define("shorts", fakes.summarize(model="s"), over="pieces")
    b.refresh("proj.shorts")
    assert b.sql("SELECT text FROM proj.pieces").fetchall() == [("alpha memo text",)]
    layer = proj.default("pieces")
    assert b.sql(f"SELECT text FROM {layer}").fetchall() == [("alpha memo text",)]   # B was never chunked
    assert b.sql("SELECT summary FROM proj.shorts").fetchall() == [("alpha memo t",)]
    assert fakes.CALLS["s"] == 1


@laceleaf.tool(columns={"seen": str})
def seen_unless_b(file: laceleaf.File) -> list[dict[str, str]] | dict[str, str]:
    return [] if file.file == "b.txt" else {"seen": file.file}


def test_scoped_status_shows_a_call_with_no_rows_as_nothing_found_and_only_its_own_files(b, tmp_path):
    for name in ("a.txt", "b.txt", "c.txt"):
        (tmp_path / name).write_text(name)
    b.add_files("files", [tmp_path / n for n in ("a.txt", "b.txt", "c.txt")])
    refs = dict(b.sql("SELECT file, unit_ref FROM files").fetchall())
    desk = b.project("desk", files="SELECT file FROM files WHERE file <> 'c.txt'")
    desk.define("seen", seen_unless_b, over="files")
    b.refresh("desk.seen")
    # A second project completes c.txt in the shared layer.
    wide = b.project("wide")
    wide.define("seen", seen_unless_b, over="files")
    assert wide.default("seen") == desk.default("seen")
    b.refresh("wide.seen")
    status_name = desk.default("seen") + "_status"
    assert len(b.sql(f'SELECT * FROM "{status_name}"').fetchall()) == 3
    settled = sorted(b.status().filter("layer = 'desk.seen'").project("unit_ref, state").fetchall())
    assert settled == sorted([(refs["a.txt"], "done"), (refs["b.txt"], "nothing_found")])   # b.txt returned []
    assert sorted(desk.status().project("unit_ref").fetchall()) == sorted([(refs["a.txt"],), (refs["b.txt"],)])


def test_rows_that_leave_a_projects_files_are_out_of_date_there_and_stay_done_in_a_sibling(b, tmp_path):
    for name in ("a", "b", "c"):
        make_pdf(tmp_path / f"{name}.pdf", 2)
    b.add_files("files", [tmp_path / "a.pdf", tmp_path / "b.pdf", tmp_path / "c.pdf"])
    b.format_views()
    b.add_table("assign", [{"id": 1, "file": "a.pdf"}, {"id": 2, "file": "b.pdf"}], key="id")
    p1 = b.project("p1", files="SELECT file FROM assign")
    p2 = b.project("p2", files="SELECT file FROM files WHERE file IN ('b.pdf', 'c.pdf')")
    for p in (p1, p2):
        p.define("seen", fakes.count_pages, over="files")
        p.define("ocr", fakes.ocr(engine="surya"), over=b.pages("pdfs"))
    assert (p1.default("seen"), p1.default("ocr")) == (p2.default("seen"), p2.default("ocr"))   # shared layers

    def states(p):
        """Each file's state, the same over files and over their two pages."""
        seen = sorted(p.sql("SELECT file, state FROM seen_status").fetchall())
        pages = sorted(p.sql("SELECT file, state FROM ocr_status").fetchall())
        assert pages == sorted(seen * 2)
        return dict(seen)

    b.refresh()
    in_p2 = {"b.pdf": "done", "c.pdf": "done"}
    assert states(p1) == {"a.pdf": "done", "b.pdf": "done"} and states(p2) == in_p2
    b.add_table("assign", [{"id": 1, "file": "a.pdf"}], key="id", mode="replace")
    assert states(p1) == {"a.pdf": "done", "b.pdf": "out_of_date"} and states(p2) == in_p2
    b.refresh("p1.seen", "p1.ocr")
    assert states(p1) == {"a.pdf": "done"} and states(p2) == in_p2
    b.project("p1", files="SELECT 'c.pdf' AS file")   # new files= SQL
    assert states(p1) == {"a.pdf": "out_of_date", "c.pdf": "done"}
    b.refresh("p1.seen", "p1.ocr")
    assert states(p1) == {"c.pdf": "done"}


def test_identical_bytes_never_cross_cite(b, tmp_path):
    make_pdf(tmp_path / "A.pdf", 3)
    (tmp_path / "B.pdf").write_bytes((tmp_path / "A.pdf").read_bytes())
    b.add_files("files", {"A.pdf": tmp_path / "A.pdf", "B.pdf": tmp_path / "B.pdf"})
    b.format_views()
    b.add_table("assignment", [{"id": 1, "file": "A.pdf"}], key="id")
    fakes.CALLS.clear()
    b.refresh(*fakes.declare_beats(b), "newsroom.ocr")
    assert fakes.CALLS["rapidocr"] == 6
    files = dict(b.sql("SELECT unit_ref, file FROM files").fetchall())
    rows = b.sql("SELECT file_ref(input_unit_ref), cite FROM newsroom.ocr").fetchall()
    assert len(rows) == 6 and {b.read(c).found_in for _, c in rows} == {"A.pdf", "B.pdf"}
    assert all(b.read(cite).found_in == files[ref] for ref, cite in rows)
    alice = b.project("alice")
    cites = [c for p in ("project_a", "project_b") for c, in alice.project(p).sql("SELECT cite FROM names").fetchall()]
    assert len(cites) == 4 and {b.read(c).found_in for c in cites} == {"A.pdf"}


@laceleaf.tool(columns={"files": str}, input="selection")
def joined_files(sel):
    return {"files": ",".join(sorted(str(r.file) for r in sel))}


def test_scoped_projects_with_the_same_grouped_recipe_each_show_their_own_groups(b, tmp_path):
    for name in ("a.txt", "b.txt"):
        (tmp_path / name).write_text(name)
    b.add_files("files", [tmp_path / "a.txt", tmp_path / "b.txt"])
    p1 = b.project("p1", files="SELECT 'a.txt' AS file")
    p2 = b.project("p2", files="SELECT 'b.txt' AS file")
    for p in (p1, p2):   # both make group g='all', from different files
        p.define("grouped", joined_files, over="SELECT *, 'all' AS g FROM files", group_by="g")
    b.refresh("p1.grouped", "p2.grouped", strict=True)
    assert p1.sql("SELECT g, files FROM grouped").fetchall() == [("all", "a.txt")]
    assert p2.sql("SELECT g, files FROM grouped").fetchall() == [("all", "b.txt")]

# ---- handles ------------------------------------------------------------------------------------------------

def test_bucket_project_and_child_handles_plan_and_refresh_the_same_recipe(b, pdfs):
    alice = b.project("alice")
    alice.define("ocr", fakes.ocr(engine="rapidocr"), over=b.pages("pdfs"))
    child = alice.project("child")
    for rel in (b["alice.ocr"], alice["ocr"], child["ocr"]):
        assert rel.fetchall() == [] and counts(rel.plan()) == "alice.ocr: 4 to run"
    child["ocr"].refresh()
    rows = sorted(child["ocr"].fetchall())
    assert len(rows) == 4 and sorted(alice["ocr"].fetchall()) == rows
    b["alice.ocr"].refresh()
    assert fakes.CALLS == {"rapidocr": 4} and sorted(b["alice.ocr"].fetchall()) == rows
    assert len(b["alice.ocr_status"].fetchall()) == len(b.sql("SELECT * FROM alice.ocr_evidence").fetchall()) == 4
    assert alice["ocr"].limit(1).plan(fakes.ocr(engine="other")).to_run == 1   # with a tool: that tool over the rows
    assert fakes.CALLS == {"rapidocr": 4}
    for call in (b["files"].plan, b["files"].refresh, b["pdfs"].refresh):
        with pytest.raises(laceleaf.LaceleafError) as exc:
            call()
        assert exc.value.code == "no_recipe"
    with pytest.raises(laceleaf.LaceleafError) as exc:
        b["alice.missing"]
    assert exc.value.code == "unknown_name"


def test_a_recipe_handle_plans_its_recipe_after_a_reopen(docs):
    docs.project("alice").define("up", local("up"), over="docs")
    docs.close()
    with laceleaf.open(docs.path) as again:
        assert again.project("alice")["up"].plan()["alice.up"].needs_tool


@laceleaf.tool(columns={"v": str})
def label(row):
    return {"v": str(row["value"])}


def _shapes(project, name):
    return {suffix: [(c, str(t)) for c, t in zip(project[name + suffix].columns, project[name + suffix].types, strict=True)]
            for suffix in ("", "_status", "_evidence")}


@pytest.mark.parametrize("case", ["keyed table", "file collection", "pages"])
def test_the_cold_handle_has_the_refreshed_columns_in_order_with_types(b, pdfs, case):
    b.add_table("items", [{"id": 3, "value": "hi"}], key="id")
    alice = b.project("alice")
    if case == "keyed table":
        alice.define("build", label, over="items")
    elif case == "file collection":
        alice.define("build", fakes.count_pages, over="files")
    else:
        alice.define("build", fakes.ocr(engine="rapidocr"), over=b.pages("pdfs"))
    cold = _shapes(alice, "build")
    alice["build"].refresh()
    assert len(alice["build"].fetchall()) > 0
    assert cold == _shapes(alice, "build")
    assert [c for c, _ in cold["_status"]] == ["unit_ref", "state", "made_by", "message", "last_attempt", "code", "ran_at",
                                                 "tokens_in", "tokens_out", "cost", "model", "settings", "file", "page"]


@laceleaf.tool(columns={"value": str, "flag": int}, name="source")
def source_with_flag(row):
    return {"value": row["value"], "flag": row["flag"]}


@laceleaf.tool(columns={"value": str}, name="source")
def source_without_flag(row):
    return {"value": row["value"]}


def test_a_broken_stage_keeps_the_refreshed_shapes_and_raises_naming_it(b):
    # Editing a saved view so that it breaks a dependent recipe is refused, so the stage breaks here through an
    # upstream recipe whose redefined tool no longer writes the `flag` column desk.build's where= reads.
    b.add_table("t", [{"id": 1, "value": "a", "flag": 1}, {"id": 2, "value": "b", "flag": 0}], key="id")
    desk = b.project("desk")
    desk.define("source", source_with_flag, over="t")
    desk.define("build", label, over="source", where="flag = 1")
    desk.define("other", label, over="t")
    b.refresh()
    refreshed = _shapes(desk, "build")
    published = {suffix: b.sql(f"SELECT * FROM desk.build{suffix}").fetchall() for suffix in ("", "_status", "_evidence")}
    assert len(published[""]) == 1

    desk.define("source", source_without_flag, over="t")
    with pytest.raises(laceleaf.LaceleafError) as exc:
        b.refresh()
    assert exc.value.code == "invalid_sql" and "desk.build" in str(exc.value) and "flag" in str(exc.value)

    # The broken stage keeps its shapes and its last published rows.
    assert _shapes(desk, "build") == refreshed
    for suffix in ("", "_status", "_evidence"):
        assert b.sql(f"SELECT count(*) FROM desk.build{suffix}").fetchone() == (len(published[suffix]),)
    assert b.sql("SELECT * FROM desk.build").fetchall() == published[""]
    assert desk["build"].fetchall() == published[""]

    # Status names the stage, the code and the missing column.
    [broken] = b.status().filter("layer = 'desk.build'").rows()
    assert (broken["unit_ref"], broken["state"], broken["code"]) == (None, "failed", "invalid_sql")
    assert "flag" in broken["message"] and "desk.build" in broken["message"]

    # Planning or refreshing the stage, or everything, raises naming it.
    for call in (b.plan, b.refresh, lambda: b.plan("desk.build"), lambda: b.refresh("desk.build"),
                 desk["build"].plan, desk["build"].refresh):
        with pytest.raises(laceleaf.LaceleafError) as exc:
            call()
        assert exc.value.code == "invalid_sql" and "desk.build" in str(exc.value)

    # The other stages stay usable.
    assert len(desk["other"].refresh().fetchall()) == 2
    assert counts(b.plan("desk.other")) == "desk.other: 2 reused"

    # Restoring the upstream declaration and refreshing it makes the stage done again.
    desk.define("source", source_with_flag, over="t")
    b.refresh("desk.source")
    b.refresh()
    assert [r["state"] for r in b.status().filter("layer = 'desk.build'").rows()] == ["done"]
    assert _shapes(desk, "build") == refreshed and len(desk["build"].fetchall()) == 1


def test_drop_forgets_a_recipe_that_nothing_reads(docs):
    b = docs
    b.define("up", local("up"), over="docs")
    b.define("down", local("down"), over="SELECT * FROM up")
    with pytest.raises(laceleaf.LaceleafError, match="used by down"):
        b.drop("up")
    b.drop("down")
    b.drop("up")
    assert counts(b.plan()) == "(no recipes)" and "up" not in b.names()

# ---- refresh ------------------------------------------------------------------------------------------------

@laceleaf.tool(columns={"summary": str})
def chunk_text(chunk: laceleaf.Chunk) -> dict[str, str]:
    return {"summary": chunk.text}


@laceleaf.tool(columns={"summary": str})
def file_name(file: laceleaf.File) -> dict[str, str]:
    return {"summary": file.file}


@pytest.fixture
def runner(monkeypatch):
    """Records `(layer, units run)` for each layer refresh runs, by wrapping the internal runner it calls."""
    from laceleaf.pipeline import run as runs

    ran = []
    real = runs.run

    def spy(bucket, fn, options):
        summary = real(bucket, fn, options)
        ran.append((options.into, summary.processed))
        return summary

    monkeypatch.setattr(runs, "run", spy)
    return ran


def test_refresh_shows_settled_layers_and_retires_replaced_ones(docs, runner):
    b = docs
    b.define("short", fakes.summarize(model="m"), over="docs")
    b.define("longer", fakes.summarize(model="n", field="summary"), over="SELECT * FROM short WHERE summary <> 'one'")
    out = b.refresh("longer")
    assert list(out) == ["short", "longer"] and [n for _, n in runner] == [2, 1]
    assert sorted(b["short"].project("summary").fetchall()) == [("one",), ("two",)]
    assert out["longer"].project("summary").fetchall() == [("two",)]
    assert set(b.names("layer")) == {"short", "longer"}   # the stages, not the layers behind them
    old = runner[0][0]
    assert b.sql(f"SELECT count(*) FROM {old}").fetchone() == (2,)
    b.define("short", fakes.summarize(model="m2", field="text"), over="docs", where="id = 1")
    assert sorted(b["short"].project("summary").fetchall()) == [("one",), ("two",)]   # held until refreshed
    runner.clear()
    b.refresh()
    assert [n for _, n in runner] == [1, 0]
    assert b["short"].project("summary").fetchall() == [("one",)] and b["longer"].fetchall() == []
    with pytest.raises(laceleaf.LaceleafError):
        b.sql(f"SELECT * FROM {old}").fetchall()   # the replaced layer is gone


def test_a_project_stage_reads_its_parents_rows_and_keeps_them_after_the_parent_changes(docs, runner):
    b = docs
    desk = b.project("desk")
    desk.define("short", fakes.summarize(model="m"), over="docs")
    desk.project("mine").define("longer", fakes.summarize(model="n", field="summary"), over="SELECT * FROM short")
    out = b.refresh("desk.mine.longer")
    assert list(out) == ["desk.mine.short", "desk.mine.longer"]
    assert sorted(b["desk.mine.longer"].project("summary").fetchall()) == [("one",), ("two",)]
    desk.define("short", fakes.summarize(model="m"), over="docs", where="id = 2")
    runner.clear()
    b.refresh("desk.mine.longer", "desk.short")
    assert [n for _, n in runner] == [0, 0, 1]   # the child's pinned stages are reused
    assert len(b["desk.mine.longer"].fetchall()) == 2 and len(b["desk.short"].fetchall()) == 1


def test_a_chunks_declaration_is_made_anew_with_its_where_subquery_at_each_refresh(docs):
    b = docs
    b.define("picked", chunk_text, over=b.chunks("docs", chars=10, where="id IN (SELECT id FROM picks)"))
    assert b.refresh()["picked"].project("summary").fetchall() == [("two",)]
    b.add_table("picks", [{"id": 1}], key="id")
    assert sorted(b.refresh()["picked"].project("summary").fetchall()) == [("one",), ("two",)]


@laceleaf.tool(columns={"loud": str})
def loud_unless_two(row):
    if row["text"] == "two":
        raise ValueError("boom")
    return {"loud": row["text"].upper()}


@laceleaf.tool(columns={"texts": str}, input="selection")
def texts_unless_two(sel):
    if sel.group_key == "two":
        raise ValueError("boom")
    return {"texts": ",".join(str(r["text"]) for r in sel)}


def test_a_stage_with_a_failed_unit_or_group_shows_the_rest_and_says_which_failed(docs):
    b = docs
    b.define("per_unit", loud_unless_two, over="docs")
    b.define("grouped", texts_unless_two, over="docs", group_by="text")
    out = b.refresh("per_unit", "grouped")
    assert (out["per_unit"].summary.failed, out["grouped"].summary.failed) == (1, 1)
    assert b.sql("SELECT loud FROM per_unit").fetchall() == [("ONE",)]
    assert b.sql("SELECT text, texts FROM grouped").fetchall() == [("one", "one")]
    failed = sorted(layer for layer, in b.errors().project("layer").fetchall())
    assert failed == ["grouped", "per_unit"]
    # A redefinition whose run fails still shows the last layer that settled, until a run of it settles.
    b.define("per_unit", loud_unless_two, over="docs", where="id = 1")
    b.refresh("per_unit")
    b.define("per_unit", loud_unless_two, over="docs", where="id = 2")
    assert b.refresh("per_unit")["per_unit"].summary.failed == 1
    assert b.sql("SELECT loud FROM per_unit").fetchall() == [("ONE",)]


def test_a_group_key_named_like_a_status_column_reports_its_value(tmp_path):
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("people", [{"id": 1, "state": "NY"}], key="id")

        @laceleaf.tool(columns={"n": int}, input="selection")
        def count(sel):
            return {"n": len(sel)}

        b.define("counts", count, over="people", group_by="state")
        b.refresh()
        rows = b.status().filter("layer = 'counts'").project("state, group_keys").fetchall()
        assert rows and all(r[0] == "done" for r in rows)
        assert [json.loads(r[1]) if isinstance(r[1], str) else r[1] for r in rows] == [{"state": "NY"}]


def test_a_group_that_failed_then_succeeded_then_vanished_leaves_no_stale_status(tmp_path):
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("items", [{"id": 1, "region": "NY"}], key="id")
        fail = {"on": True}

        @laceleaf.tool(columns={"n": int}, input="selection")
        def count(sel):
            if fail["on"]:
                raise ValueError("first try fails")
            return {"n": len(sel)}

        b.define("by_reg", count, over="items", group_by="region")
        b.refresh()
        fail["on"] = False
        b.add_table("items", [{"id": 2, "region": "NY"}], key="id")
        b.refresh()
        assert b.errors().filter("layer = 'by_reg'").fetchall() == []
        direct = b.sql("SELECT state FROM by_reg_status").fetchall()
        assert direct == [("done",)]   # the view itself agrees with b.status(): NY's latest attempt only
        b.add_table("items", [{"id": 3, "region": "CA"}], key="id", mode="replace")
        b.refresh()
        assert b.errors().filter("layer = 'by_reg'").fetchall() == []
        assert b.sql("SELECT count(*) FROM by_reg_status").fetchone() == (1,)   # NY is gone, CA is the one row
        keys = [json.loads(r[0]) if isinstance(r[0], str) else r[0]
                for r in b.status().filter("layer = 'by_reg'").project("group_keys").fetchall()]
        assert keys == [{"region": "CA"}]


def test_stages_that_fork_and_rejoin_rerun_only_the_edited_rows_group(b):
    b.add_table("items", [{"id": i, "grp": f"g{i % 3}", "val": i} for i in range(9)], key="id")

    @laceleaf.tool(columns={"grp": str, "val": int})
    def base_fn(row):
        return {"grp": str(row["grp"]), "val": int(row["val"])}

    @laceleaf.tool(columns={"grp": str, "x": int})
    def left(row):
        return {"grp": str(row["grp"]), "x": int(row["val"]) + 1}

    @laceleaf.tool(columns={"y": int})
    def right(row):
        return {"y": int(row["val"]) * 2}

    @laceleaf.tool(columns={"total": int}, input="selection")
    def summarize(sel):
        return {"total": sum(int(r["x"]) for r in sel)}

    b.define("base", base_fn, over="items")
    b.define("lbranch", left, over="base")
    b.define("rbranch", right, over="base")
    b.define(
        "summary",
        summarize,
        over="SELECT l.unit_ref, l.grp FROM lbranch l JOIN rbranch r ON l.id = r.id AND r.y >= 0",
        group_by="grp",
    )

    assert list(b.plan()) == ["base", "lbranch", "rbranch", "summary"]   # the shared stage is planned once
    b.refresh()
    assert all(stage.to_run == 0 for stage in b.plan().values())
    before = dict(b.sql("SELECT grp, total FROM summary ORDER BY grp").fetchall())
    assert len(before) == 3

    # Update one source row in g0: only g0 recomputes
    b.add_table("items", [{"id": 0, "grp": "g0", "val": 100}], key="id")
    inc = b.refresh()
    assert [inc[name].summary.processed for name in ("base", "lbranch", "rbranch")] == [1, 1, 1]
    assert inc["summary"].summary.processed == 1
    assert inc["summary"].summary.reused == 2
    after = dict(b.sql("SELECT grp, total FROM summary ORDER BY grp").fetchall())
    assert after["g1"] == before["g1"] and after["g2"] == before["g2"]
    assert after["g0"] != before["g0"]


def test_a_new_row_passes_through_stages_that_fork_and_rejoin_three_times(b):
    b.add_table("items", [{"id": i} for i in range(6)], key="id")

    def stage(name):
        @laceleaf.tool(name=f"node_{name}", columns={"tag": str})
        def node(row):
            return {"tag": f"{name}:{row['id']}"}

        return node

    b.define("d0", stage("d0"), over="items")
    for level in (1, 2, 3):
        for side in "ab":
            b.define(f"{side}{level}", stage(f"{side}{level}"), over=f"d{level - 1}")
        b.define(
            f"d{level}", stage(f"d{level}"), over=f"SELECT a.unit_ref, a.id FROM a{level} a JOIN b{level} b ON a.id = b.id"
        )

    plan = b.plan()
    assert plan["d0"].to_run == 6 and plan["d3"].pending is not None
    assert b.refresh()["d3"].summary.processed == 6
    assert all((s.to_run, s.reused) == (0, 6) for s in b.plan().values())
    assert all((r.summary.processed, r.summary.reused) == (0, 6) for r in b.refresh().values())

    b.add_table("items", [{"id": 6}], key="id")
    again = b.refresh()
    assert len(again) == 10
    assert all((r.summary.processed, r.summary.reused) == (1, 6) for r in again.values())
    assert b.sql("SELECT count(*) FROM d3").fetchone() == (7,)


def test_a_refresh_splits_a_failing_batch_down_to_the_bad_row(b):
    b.add_table("items", [{"id": i} for i in range(8)], key="id")
    sizes = []

    @laceleaf.tool(columns={"val": int})
    def fails_on_5(batch: laceleaf.Batch):
        sizes.append(len(batch))
        if any(u["id"] == 5 for u in batch):
            raise ValueError("bad row 5")
        return [u.result(val=u["id"] * 10) for u in batch]

    b.define("out", fails_on_5, over="items", batch=8)
    for expected in ([8, 4, 4, 2, 1, 1, 2], [1]):   # the second refresh retries only the bad row
        sizes.clear()
        b.refresh("out")
        assert sizes == expected
        assert sorted(b.sql("SELECT id, val FROM out").fetchall()) == [(i, i * 10) for i in range(8) if i != 5]
        ((message,),) = b.sql("SELECT message FROM out_status WHERE state = 'failed'").fetchall()
        assert "bad row 5" in message


def test_a_strict_refresh_publishes_the_stages_that_finished_before_the_failure(docs):
    b = docs
    b.define("good", local("good"), over="docs")

    @laceleaf.tool(columns={"out": str})
    def broken(row):
        raise RuntimeError("boom")

    b.define("bad", broken, over="SELECT * FROM good")
    with pytest.raises(laceleaf.LaceleafError):
        b.refresh(strict=True)
    assert b.sql("SELECT v FROM good").fetchall() == [("x",)] * 2
    assert b.sql("SELECT DISTINCT state FROM good_status").fetchall() == [("done",)]
    assert b.sql("SELECT out FROM bad").fetchall() == []


def test_strict_refresh_publishes_partial_results_and_holds_previous_on_redefine(tmp_path):
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("t", [{"id": 1, "v": 10}, {"id": 2, "v": 20}, {"id": 3, "v": 30}], key="id")
        refs = {int(i): str(r) for i, r in b.sql("SELECT id, unit_ref FROM t ORDER BY id").fetchall()}
        fail_ids = {2}

        @laceleaf.tool(columns={"out": int}, name="flaky_v", version=1)
        def flaky_v1(row):
            if row["id"] in fail_ids:
                raise ValueError("bad row")
            return {"out": int(row["v"])}

        @laceleaf.tool(columns={"out": int}, name="flaky_v", version=2)
        def flaky_v2(row):
            if row["id"] in fail_ids:
                raise ValueError("bad row v2")
            return {"out": int(row["v"]) * 10}

        desk = b.project("desk")
        desk.define("f", flaky_v1, over="t")

        # Initial strict refresh fails on row 2: row 1 is saved and published, row 2 is failed, no internal layer leaks
        with pytest.raises(laceleaf.LaceleafError, match="bad row"):
            desk.refresh(strict=True)
        assert set(b.names()) == {"t", "desk.f"}
        assert desk.sql("SELECT id, out FROM f ORDER BY id").fetchall() == [(1, 10)]
        states = dict(desk.status().project("unit_ref, state").fetchall())
        assert states == {refs[1]: "done", refs[2]: "failed"}

        # Fixing row 2 reuses row 1 and settles all 3 rows
        fail_ids.clear()
        summary = b.refresh(strict=True)["desk.f"].summary
        assert (summary.reused, summary.processed, summary.failed) == (1, 2, 0)
        assert desk.sql("SELECT id, out FROM f ORDER BY id").fetchall() == [(1, 10), (2, 20), (3, 30)]

        # Redefined strict refresh failing on row 2 keeps showing v1 rows, leaks no layer, and reports failure
        fail_ids.add(2)
        desk.define("f", flaky_v2, over="t")
        with pytest.raises(laceleaf.LaceleafError, match="bad row v2"):
            desk["f"].refresh(strict=True)
        assert set(b.names()) == {"t", "desk.f"}
        assert desk.sql("SELECT id, out FROM f ORDER BY id").fetchall() == [(1, 10), (2, 20), (3, 30)]
        err_rows = b.errors().filter("layer = 'desk.f'").project("unit_ref, message").fetchall()
        assert len(err_rows) == 1 and err_rows[0][0] == refs[2] and "bad row v2" in str(err_rows[0][1])

        # Fixing v2 reuses row 1 from the failed strict attempt and publishes v2
        fail_ids.clear()
        summary2 = desk.refresh(strict=True)["desk.f"].summary
        assert (summary2.reused, summary2.processed, summary2.failed) == (1, 2, 0)
        assert desk.sql("SELECT id, out FROM f ORDER BY id").fetchall() == [(1, 100), (2, 200), (3, 300)]
        assert b.errors().fetchall() == []


def test_interrupted_refresh_marks_partial_layer_without_leaking_name(tmp_path):
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_table("t", [{"id": 1}, {"id": 2}, {"id": 3}], key="id")
        refs = {int(i): str(r) for i, r in b.sql("SELECT id, unit_ref FROM t ORDER BY id").fetchall()}
        stop_ids = {2}

        @laceleaf.tool(columns={"v": int}, name="interrupt_tool")
        def interrupt_tool(row):
            if row["id"] in stop_ids:
                raise KeyboardInterrupt
            return {"v": int(row["id"]) * 2}

        b.define("ocr", interrupt_tool, over="t")
        with pytest.raises(KeyboardInterrupt):
            b.refresh()
        stop_ids.clear()
        assert set(b.names()) == {"t", "ocr"}
        assert b.sql("SELECT id, v FROM ocr ORDER BY id").fetchall() == [(1, 2)]
        lines = str(b.plan()).splitlines()
        assert f"notice: 1 call was interrupted last time (crash or kill): {refs[2]}" in lines[1:]


def test_status_over_named_recipe_stage_and_chunks(b):
    """Status projection must match hashed backing unit_refs exposed by a named recipe stage (ordinary rows & chunks)."""
    b.add_table("docs", [{"id": 1, "body": "alpha"}], key="id")

    @laceleaf.tool(columns={"body": str})
    def copy(row: laceleaf.Row):
        return {"body": row["body"]}

    @laceleaf.tool(columns={"piece": str})
    def copy_chunk(chunk: laceleaf.Chunk):
        return {"piece": chunk.text}

    b.define("copied", copy, over="docs")
    b.refresh()

    b["copied"].run(copy, into="second", strict=True)
    assert b.sql("SELECT state FROM second_status").fetchall() == [("done",)]

    b.chunks("copied", chars=3, field="body").run(copy_chunk, into="second_chunks", strict=True)
    assert b.sql("SELECT state FROM second_chunks_status").fetchall() == [("done",), ("done",)]

# ---- a stage shows its last settled result until it is refreshed itself --------------------------------------

CALLS: Counter = Counter()
FAIL: Counter = Counter()   # a tool name fails every unit, (name, x) one; a set would be part of the tool code


def make_up(k):
    @laceleaf.tool(columns={"u": int}, name="up", version=k)
    def up(row):
        if "up" in FAIL:
            raise ValueError("boom")
        return {"u": row["x"] * k}
    return up


def make_down(name):
    @laceleaf.tool(columns={"w": int}, name=name)
    def down(row):
        CALLS[name] += 1
        if name in FAIL or (name, row["x"]) in FAIL:
            raise ValueError("boom")
        (rows,) = row.using.values()
        return {"w": rows[0]["u"]}
    return down


@pytest.fixture
def chain(b):
    CALLS.clear()
    FAIL.clear()
    b.add_table("t1", [{"id": i, "x": i} for i in (1, 2, 3)], key="id")
    b.define("up", make_up(1), over="t1")
    b.define("down", make_down("down"), over="t1", using="up")
    b.refresh()
    assert ws(b) == [1, 2, 3]
    return b


def ws(b, name="down"):
    return sorted(w for w, in b.sql(f"SELECT w FROM {name}").fetchall())


def states(b, name="down"):
    return sorted(r[2] for r in b.status().fetchall() if r[0] == name)


def own_states(b, name="down"):
    return sorted(s for s, in b.sql(f"SELECT state FROM {name}_status").fetchall())


def test_refreshing_only_the_upstream_keeps_the_downstream_result_out_of_date_until_its_own_refresh(chain):
    b = chain
    original = b.plan()["down"].layer
    b.define("up", make_up(2), over="t1")
    b.refresh("up")
    assert CALLS["down"] == 3 and ws(b) == [1, 2, 3]
    assert states(b) == own_states(b) == ["out_of_date"] * 3
    stage = b.plan()["down"]
    assert stage.state == "planned" and stage.to_run == 3 and stage.layer != original

    FAIL["down"] = 1
    b.refresh("down")
    assert ws(b) == [1, 2, 3]
    b.define("up", make_up(3), over="t1")   # edited again while down has failed
    b.refresh("up")
    assert ws(b) == [1, 2, 3] and states(b) == ["out_of_date"] * 3

    b.close()
    with laceleaf.open(b.path) as b:
        before = head(b)
        b.define("up", make_up(3), over="t1")
        b.define("down", make_down("down"), over="t1", using="up")
        assert head(b) == before
        assert ws(b) == [1, 2, 3] and states(b) == own_states(b) == ["out_of_date"] * 3
        b.refresh("up")
        assert b.sql(f'SELECT count(*) FROM "{original}"').fetchone() == (3,)   # the layer it shows is not swept
        FAIL.clear()
        b.refresh("down")
        assert ws(b) == [3, 6, 9] and states(b) == ["done"] * 3
        with pytest.raises(laceleaf.LaceleafError):
            b.sql(f'SELECT * FROM "{original}"').fetchall()

        # A failed new unit leaves the published rows as they are, in the same layer.
        layer = b.plan()["down"].layer
        b.add_table("t1", [{"id": 4, "x": 4}], key="id")
        FAIL[("down", 4)] = 1
        b.refresh()
        assert b.plan()["down"].layer == layer and ws(b) == [3, 6, 9]
        assert states(b) == ["done", "done", "done", "failed"]
        FAIL.clear()
        b.refresh()
        assert ws(b) == [3, 6, 9, 12] and states(b) == ["done"] * 4


def test_a_refresh_whose_units_all_wait_keeps_the_published_result(chain):
    b = chain
    old = b.plan()["down"].layer
    b.define("up", make_up(2), over="t1")
    FAIL["up"] = 1
    b.refresh()   # up fails every unit, so every unit of down waits
    assert CALLS["down"] == 3 and ws(b) == [1, 2, 3]
    assert b.sql("SELECT state, last_attempt FROM down_status").fetchall() == [("out_of_date", "waiting")] * 3
    FAIL.clear()
    b.refresh()
    assert ws(b) == [2, 4, 6] and states(b) == ["done"] * 3
    with pytest.raises(laceleaf.LaceleafError):
        b.sql(f'SELECT * FROM "{old}"').fetchall()


def test_a_refresh_over_an_empty_selection_publishes_an_empty_result(chain):
    b = chain
    old = b.plan()["down"].layer
    b.define("down", make_down("down"), over="SELECT unit_ref FROM t1 WHERE x = 9", using="up")
    b.refresh("down")
    with pytest.raises(laceleaf.LaceleafError):
        b.sql(f'SELECT * FROM "{old}"').fetchall()
    b.close()
    with laceleaf.open(b.path) as again:
        assert ws(again) == [] and states(again) == [] and own_states(again) == []


@laceleaf.tool(columns={"w": int})
def read_up(row):
    return {"w": row["u"]}


def test_stages_read_what_their_upstream_published_earlier_in_the_same_refresh(b):
    FAIL.clear()
    b.add_table("t1", [{"id": 1, "x": 2}], key="id")
    west, east = b.project("west"), b.project("east")
    west.define("up", make_up(1), over="t1")
    west.define("down", read_up, over="SELECT * FROM up")
    east.define("down", read_up, over="SELECT * FROM west.up")
    b.refresh()
    assert ws(b, "west.down") == ws(b, "east.down") == [2]
    west.define("up", make_up(3), over="t1")
    b.refresh()
    assert ws(b, "west.down") == ws(b, "east.down") == [6]
    assert own_states(b, "west.down") == own_states(b, "east.down") == ["done"]


def test_a_saved_view_keeps_the_replaced_layer_it_reads_until_the_view_is_dropped(docs):
    b = docs
    b.define("short", fakes.summarize(model="v1"), over="docs")
    b.refresh()
    old = b.plan("short")["short"].layer
    b.save_view("baseline", f'SELECT summary FROM "{old}"')
    b.save_view("baseline_count", "SELECT count(*) AS n FROM baseline")
    b.define("short", fakes.summarize(model="v2"), over="docs", where="id = 1")
    b.refresh()
    assert b.sql("SELECT n FROM baseline_count").fetchone() == (2,)
    assert b.sql("SELECT summary FROM short").fetchall() == [("one",)]
    b.drop_view("baseline_count")
    b.refresh()
    assert sorted(b.sql("SELECT summary FROM baseline").fetchall()) == [("one",), ("two",)]
    b.drop_view("baseline")
    b.refresh()
    with pytest.raises(laceleaf.LaceleafError):
        b.sql(f'SELECT * FROM "{old}"').fetchall()
