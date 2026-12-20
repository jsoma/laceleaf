"""What a recipe keeps when the bucket is opened again, mostly in a new process: its tool, code, input mode, batch= and
parallel=, and the saved views that read it."""
import threading

import pyarrow as pa
import pytest
from pr3_fakes import counts, in_new_process

import laceleaf
from laceleaf import ConfiguredTool, LaceleafError

# Tools a new process imports from this module.

BATCH_SIZES: list[int] = []
ACTIVE = {"now": 0, "peak": 0}
_LOCK = threading.Lock()
_BARRIER = threading.Barrier(4, timeout=5.0)


@laceleaf.tool(columns={"val": int, "batch_len": int}, version=1)
def batched(batch: laceleaf.Batch):
    BATCH_SIZES.append(len(batch))
    return [u.result(val=u["id"] * 10, batch_len=len(batch)) for u in batch]


@laceleaf.tool(columns={"val": int}, version=1)
def overlapping(row: laceleaf.Row, *, barrier_min_id: int = 999):
    """Rows from `barrier_min_id` up wait until four of them run at once."""
    with _LOCK:
        ACTIVE["now"] += 1
        ACTIVE["peak"] = max(ACTIVE["peak"], ACTIVE["now"])
    try:
        if row["id"] >= barrier_min_id:
            _BARRIER.wait()
        return {"val": row["id"] + 1}
    finally:
        with _LOCK:
            ACTIVE["now"] -= 1


@laceleaf.tool(columns={"doubled": int})
def double_x(row: laceleaf.Row):
    return {"doubled": row["x"] * 2}


@laceleaf.tool(columns={"tripled": int})
def triple_doubled(row: laceleaf.Row):
    return {"tripled": row["doubled"] * 3}


@laceleaf.tool(columns={"kind": str}, input="selection")
def classify(unit):
    return {"kind": type(unit).__name__}


# ---- the tool and its code ---------------------------------------------------------------------------------

def test_a_tool_made_in_a_function_needs_defining_again_after_a_reopen(b):
    calls = []

    def marks():
        @laceleaf.tool(columns={"text": str}, name="marks")
        def run(row):
            calls.append(row["id"])
            return {"text": "x"}
        return run

    b.add_table("items", [{"id": 1}, {"id": 2}], key="id")
    b.define("marks", marks(), over="items")
    b.refresh()
    b.close()
    with laceleaf.open(b.path) as again:
        plan = again.plan()
        assert plan["marks"].needs_tool and counts(plan) == "marks: needs_tool (define it in this process)"
        with pytest.raises(LaceleafError) as exc:
            again.refresh()
        assert exc.value.code == "needs_tool" and calls == [1, 2]
        again.define("marks", marks(), over="items")
        again.refresh()
        assert calls == [1, 2]   # the same code and settings: everything is reused


TOOL = """
import laceleaf

@laceleaf.tool(columns={{"label": str}})
def label(file):
    return {{"label": {label!r}}}
"""


def test_changed_tool_code_reports_needs_tool_in_a_new_process(tmp_path):
    mods = tmp_path / "mods"
    mods.mkdir()
    (mods / "labeler.py").write_text(TOOL.format(label="first"))
    (tmp_path / "a.txt").write_text("a")
    (tmp_path / "b.txt").write_text("b")
    bucket = tmp_path / "bucket"
    first = in_new_process(f"""
        import json, laceleaf, labeler
        with laceleaf.open({str(bucket)!r}, create=True) as b:
            b.add_files("files", [{str(tmp_path / 'a.txt')!r}])
            b.define("labels", labeler.label, over="files")
            b.refresh()
            print(json.dumps(b.sql("SELECT label FROM labels").fetchall()))
    """, mods)
    assert first == [["first"]]
    (mods / "labeler.py").write_text(TOOL.format(label="updated"))
    second = in_new_process(f"""
        import json, laceleaf
        from pr3_fakes import counts
        with laceleaf.open({str(bucket)!r}) as b:
            b.add_files("files", [{str(tmp_path / 'a.txt')!r}, {str(tmp_path / 'b.txt')!r}])
            plan = b.plan()
            try:
                b.refresh()
                code = None
            except laceleaf.LaceleafError as e:
                code = e.code
            print(json.dumps({{"plan": counts(plan), "state": plan["labels"].state, "refresh": code,
                               "rows": b.sql("SELECT label FROM labels").fetchall()}}))
    """, mods)
    assert second["state"] == "needs_tool" and second["refresh"] == "needs_tool"
    assert second["plan"].startswith("labels: needs_tool") and second["rows"] == [["first"]]


# ---- batch= and parallel= ----------------------------------------------------------------------------------

def test_embed_recipes_keep_their_batch_sizes_in_a_new_process(tmp_path):
    mods = tmp_path / "mods"
    mods.mkdir()
    (mods / "counting_embedder.py").write_text("""
import json, pyarrow as pa, laceleaf, laceleaf_tools
CALLS = []

def encode(items, dim=None):
    CALLS.append(len(items))
    return [[float(len(t) + i + 1) for i in range(dim)] for t in items]

def calls_by_recipe(b):
    out = {}
    for name in ("default", "sixteen", "single"):
        CALLS.clear()
        b.refresh(name)
        out[name] = list(CALLS)
    return out

laceleaf_tools.register_embedder("counting", encode, version="1")
""")
    bucket = str(tmp_path / "bucket")
    first = in_new_process(f"""
        from counting_embedder import *
        with laceleaf.open({bucket!r}, create=True) as b:
            b.add_table("docs", [{{"id": i, "text": f"doc {{i}}"}} for i in range(5)], key="id")
            for name, batch in (("default", {{}}), ("sixteen", {{"batch": 16}}), ("single", {{"batch": None}})):
                b.define(name, laceleaf_tools.embed(field="text", engine="counting", dim=4, **batch), over="docs")
            print(json.dumps([calls_by_recipe(b), [b.recipe(n).get("batch") for n in ("default", "sixteen", "single")]]))
    """, mods)
    assert first == [{"default": [5], "sixteen": [5], "single": [1] * 5}, [64, 16, None]]
    second = in_new_process(f"""
        from counting_embedder import *
        with laceleaf.open({bucket!r}) as b:
            plan = [[s.state, s.to_run, s.reused] for s in b.plan().values()]
            b.add_table("docs", [{{"id": i, "text": f"new {{i}}"}} for i in range(5, 25)], key="id")
            print(json.dumps([plan, calls_by_recipe(b)]))
    """, mods)
    assert second == [[["planned", 0, 5]] * 3, {"default": [20], "sixteen": [16, 4], "single": [1] * 20}]


def test_a_changed_batch_reruns_every_row(b):
    b.add_table("items", pa.table({"id": list(range(8))}), key="id")
    BATCH_SIZES.clear()
    b.define("rb", batched, over="items", batch=4)
    first = b.plan("rb")["rb"].layer
    b.refresh("rb")
    assert BATCH_SIZES == [4, 4] and b.recipe("rb")["batch"] == 4
    b.define("rb", batched, over="items", batch=2)
    plan = b.plan("rb")["rb"]
    assert plan.layer != first and (plan.to_run, plan.reused) == (8, 0)
    BATCH_SIZES.clear()
    b.refresh("rb")
    assert BATCH_SIZES == [2, 2, 2, 2] and b.recipe("rb")["batch"] == 2
    assert b.sql("SELECT DISTINCT batch_len FROM rb").fetchall() == [(2,)]
    desk = b.project("desk")
    BATCH_SIZES.clear()
    desk.define("rb", batched, over="items", batch=3, parallel=2)
    desk.refresh("rb")
    assert sorted(BATCH_SIZES) == [2, 3, 3]
    # For a tool that takes one row, batch= is part of the identity too.
    b.define("one", overlapping, over="items")
    unbatched = b.plan("one")["one"].layer
    b.define("one", overlapping, over="items", batch=4)
    assert b.plan("one")["one"].layer != unbatched


def test_a_changed_parallel_reuses_every_row_and_holds_in_a_new_process(b):
    b.add_table("items", pa.table({"id": [1, 2, 3, 4]}), key="id")
    b.define("par", overlapping(barrier_min_id=5), over="items")
    assert b.recipe("par")["parallel"] == 1 and "batch" not in b.recipe("par")
    b.refresh("par")
    layer = b.plan("par")["par"].layer
    b.define("par", overlapping(barrier_min_id=5), over="items", parallel=4)
    plan = b.plan("par")["par"]
    assert plan.layer == layer and (plan.to_run, plan.reused) == (0, 4)
    assert b.recipe("par")["parallel"] == 4
    b.close()
    out = in_new_process(f"""
        import json, pyarrow as pa, laceleaf, test_recipe_reopen as mod
        with laceleaf.open({str(b.path)!r}) as b:
            b.add_table("items", pa.table({{"id": [5, 6, 7, 8]}}), key="id")
            plan = b.plan("par")["par"]
            b.refresh("par", strict=True)
            rows = b.sql("SELECT count(*) FROM par").fetchone()[0]
            print(json.dumps([plan.reused, plan.to_run, mod.ACTIVE["peak"], rows]))
    """)
    assert out == [4, 4, 4, 8]


def test_a_configured_tools_batch_and_parallel_hold_in_a_new_process_and_define_overrides_them(b):
    b.add_table("items", pa.table({"id": [1, 2, 3, 4]}), key="id")
    tool = ConfiguredTool(fn=batched, batch=4, parallel=2)
    b.define("own", tool, over="items")
    b.define("override", tool, over="items", batch=2, parallel=3)
    b.refresh()
    b.close()
    out = in_new_process(f"""
        import json, pyarrow as pa, laceleaf, test_recipe_reopen as mod
        with laceleaf.open({str(b.path)!r}) as b:
            b.add_table("items", pa.table({{"id": [5, 6, 7, 8]}}), key="id")
            out = {{}}
            for name in ("own", "override"):
                recipe, reused = b.recipe(name), b.plan(name)[name].reused
                mod.BATCH_SIZES.clear()
                b.refresh(name)
                lens = b.sql(f"SELECT DISTINCT batch_len FROM {{name}}").fetchall()
                out[name] = [recipe["batch"], recipe["parallel"], reused, mod.BATCH_SIZES[:], lens]
            print(json.dumps(out))
    """)
    assert out == {"own": [4, 2, 4, [4], [[4]]], "override": [2, 3, 4, [2, 2], [[2]]]}


def test_define_refuses_an_invalid_batch_or_parallel_and_writes_nothing(b):
    b.add_table("items", pa.table({"id": [1]}), key="id")
    desk = b.project("desk")
    before = b.catalog.head_revision()
    for bad in (0, -1, True, False, 1.5, "4"):
        for setting in ("batch", "parallel"):
            for owner in (b, desk):
                with pytest.raises(LaceleafError) as exc:
                    owner.define("bad", overlapping, over="items", **{setting: bad})
                assert exc.value.code == "invalid_argument"
            with pytest.raises(LaceleafError) as exc:
                b.define("bad", ConfiguredTool(fn=overlapping, **{setting: bad}), over="items")
            assert exc.value.code == "invalid_argument"
    assert b.catalog.head_revision() == before


def test_projects_sharing_a_layer_keep_their_own_parallel_across_restore_and_reopen(b):
    b.add_table("items", pa.table({"id": [1, 2, 3, 4]}), key="id")
    alice, bob = b.project("alice"), b.project("bob")
    for owner, parallel in ((alice, 1), (bob, 4), (b, 2)):
        owner.define("results", overlapping, over="items", parallel=parallel)
    layer = b.plan("results")["results"].layer
    assert alice.default("results") == bob.default("results") == layer

    def parallels(b):
        return [b.recipe(name)["parallel"] for name in ("alice.results", "bob.results", "results")]

    assert parallels(b) == [1, 4, 2]
    alice.refresh("results")
    assert bob.plan("results")["bob.results"].reused == 4
    b.snapshot("before")
    bob.define("results", overlapping, over="items", parallel=None)   # back to the default, the same layer
    assert parallels(b) == [1, 1, 2] and bob.plan("results")["bob.results"].reused == 4
    b.restore("before")
    assert parallels(b) == [1, 4, 2]
    b.close()
    with laceleaf.open(b.path) as again:
        assert parallels(again) == [1, 4, 2]
        again.drop("bob.results")
        with pytest.raises(LaceleafError) as exc:
            again.recipe("bob.results")
        assert exc.value.code == "unknown_name"
        assert [again.recipe(name)["parallel"] for name in ("alice.results", "results")] == [1, 2]


# ---- the input mode ----------------------------------------------------------------------------------------

def test_define_refuses_a_selection_tool_decorated_or_configured(b):
    def kind(rows):
        return {"kind": "all"}

    b.add_table("items", [{"id": 1}], key="id")
    for tool in (classify, ConfiguredTool(fn=kind, columns={"kind": str}, input="selection")):
        with pytest.raises(LaceleafError, match=r"run selection tools with run\(\)") as exc:
            b.define("k", tool, over="items")
        assert exc.value.code == "invalid_argument"


def test_a_unit_override_of_a_selection_tool_survives_reopening_before_and_after_the_first_refresh(b):
    b.add_table("items", [{"id": 1}, {"id": 2}], key="id")
    b.define("k", ConfiguredTool(fn=classify, input="unit"), over="items")
    b.close()
    with laceleaf.open(b.path) as again:
        again.refresh()
        assert again.sql("SELECT kind FROM k").fetchall() == [("Row",)] * 2
    with laceleaf.open(b.path) as again:
        again.add_table("items", [{"id": 3}], key="id")
        assert counts(again.plan()) == "k: 1 to run, 2 reused"
        again.refresh()
        assert again.sql("SELECT kind FROM k").fetchall() == [("Row",)] * 3


# ---- saved views over recipes ------------------------------------------------------------------------------

def test_saved_views_over_recipes_made_before_or_after_the_refresh_survive_reopening(b):
    b.add_table("items", [{"id": 1, "x": 3}, {"id": 2, "x": 5}], key="id")
    desk = b.project("desk")
    for owner in (b, desk, desk.project("sub")):
        owner.define("doubles", double_x, over="items")
    b.save_view("root_view", "SELECT id, doubled FROM doubles")
    b.save_view("desk_view", "SELECT id, doubled FROM desk.doubles")
    b.save_view("sub_view", "SELECT id, doubled FROM desk__sub.doubles")
    b.save_view("chained", "SELECT id, doubled + 1 AS more FROM root_view")
    b.close()

    def read(options="", then="pass"):
        """Every saved view's rows in a new process, by handle and by SQL."""
        return in_new_process(f"""
            import json, laceleaf
            with laceleaf.open({str(b.path)!r}{options}) as b:
                names = [n for n, kind in b.names().items() if kind == "view"]
                out = {{n: [sorted(b[n].fetchall()), sorted(b.sql(f"SELECT * FROM {{n}}").fetchall())] for n in names}}
                {then}
            print(json.dumps(out))
        """)

    views = ("root_view", "desk_view", "sub_view", "chained")
    then = "b.refresh(); b.save_view('late', 'SELECT id, doubled FROM desk.doubles'); b.snapshot('s1')"
    assert read(then=then) == {name: [[], []] for name in views}
    rows, more = [[1, 6], [2, 10]], [[1, 7], [2, 11]]
    expected = {name: [rows, rows] for name in ("root_view", "desk_view", "sub_view", "late")} | {"chained": [more, more]}
    assert read() == read(", snapshot='s1'") == expected


def test_recipes_and_saved_views_that_read_each_other_in_turn_survive_reopening(b):
    b.add_table("items", [{"id": 1, "x": 1}, {"id": 2, "x": 4}, {"id": 3, "x": 7}], key="id")
    b.save_view("v0", "SELECT * FROM items WHERE x >= 4")
    b.define("r1", double_x, over="v0")
    b.save_view("v1", "SELECT unit_ref, id, doubled FROM r1")
    b.define("r2", triple_doubled, over="v1")
    b.refresh()
    b.save_view("v2", "SELECT id, tripled FROM r2")
    b.save_view("v3", "SELECT id, tripled + 100 AS total FROM v2")
    b.close()
    assert in_new_process(f"""
        import json, laceleaf
        with laceleaf.open({str(b.path)!r}) as b:
            columns = {{"v0": "id, x", "v1": "id, doubled", "v2": "*", "v3": "*"}}
            print(json.dumps({{v: sorted(b.sql(f"SELECT {{c}} FROM {{v}}").fetchall()) for v, c in columns.items()}}))
    """) == {
        "v0": [[2, 4], [3, 7]],
        "v1": [[2, 8], [3, 14]],
        "v2": [[2, 24], [3, 42]],
        "v3": [[2, 124], [3, 142]],
    }
