"""`@laceleaf.tool(version=...)` pins a tool: the version stands in for its code, so edits rerun nothing until it moves."""
import importlib
import itertools
import os
import time

from pr3_fakes import in_new_process

_LATER = itertools.count(1)


def write(path, text):
    """Write a module a new process imports, dated later than its cached bytecode (which keys on whole seconds)."""
    path.write_text(text)
    stamp = time.time() + 10 * next(_LATER)
    os.utime(path, (stamp, stamp))

TOOL = '''
import laceleaf

PREFIX = "s:"


def shorten(text):
    return text[:4]


@laceleaf.tool(columns={{"summary": str}}{version})
def summarize(row, *, model="a"):
    return {{"summary": PREFIX + shorten(row["memo"])}}
'''

EDITED = '''
import laceleaf

PREFIX = "summary:"


def shorten(text):
    return text[:6].strip()


@laceleaf.tool(columns={{"summary": str}}{version})
def summarize(row, *, model="a"):
    out = PREFIX + shorten(row["memo"])
    return {{"summary": out}}
'''


def source(template, version):
    return template.format(version="" if version is None else f", version={version!r}")


def pin_notice(name, version, parts):
    return (f"tool {name!r} is pinned at version {version} and its code differs from when the pin was recorded "
            f"({parts}): results made before the edit are kept until the version changes")


def step(bucket, mods, call, over="memos"):
    """Plan then run `call` (a tool expression over `summ`) in a new process; return the plan and the summary."""
    return in_new_process(f"""
        import json, laceleaf, summ
        with laceleaf.open({str(bucket)!r}) as b:
            tool = {call}
            p = b.plan(tool, over={over!r}, into="summaries")
            s = b.run(tool, over={over!r}, into="summaries").summary
            print(json.dumps({{"plan": str(p), "notices": p.notices, "processed": s.processed, "reused": s.reused,
                               "summary": str(s), "run_notices": s.notices,
                               "rows": sorted(r for r, in b.sql("SELECT summary FROM summaries").fetchall())}}))
    """, mods)


def setup(tmp_path, template, version):
    mods = tmp_path / "mods"
    mods.mkdir()
    write(mods / "summ.py", source(template, version))
    bucket = tmp_path / "bucket"
    in_new_process(f"""
        import json, laceleaf
        with laceleaf.open({str(bucket)!r}, create=True) as b:
            b.add_table("memos", [{{"id": 1, "memo": "alpha beta"}}, {{"id": 2, "memo": "gamma delta"}}], key="id")
        print(json.dumps(None))
    """)
    return mods, bucket


def test_a_pinned_tool_reruns_nothing_after_edits_to_its_body_helper_and_constant(tmp_path):
    mods, bucket = setup(tmp_path, TOOL, 3)
    first = step(bucket, mods, "summ.summarize")
    assert first["processed"] == 2 and first["rows"] == ["s:alph", "s:gamm"]

    write(mods / "summ.py", source(EDITED, 3))
    again = step(bucket, mods, "summ.summarize")
    assert (again["processed"], again["reused"]) == (0, 2)
    assert again["rows"] == ["s:alph", "s:gamm"]
    assert not [n for n in again["run_notices"] if "rerun" in n]


def test_bumping_the_version_reruns_everything_as_tool_changed(tmp_path):
    mods, bucket = setup(tmp_path, TOOL, 3)
    step(bucket, mods, "summ.summarize")
    write(mods / "summ.py", source(EDITED, 3))
    step(bucket, mods, "summ.summarize")

    write(mods / "summ.py", source(EDITED, 4))
    bumped = step(bucket, mods, "summ.summarize")
    assert bumped["processed"] == 2
    assert "2 rerun (tool changed)" in bumped["plan"] and "2 rerun (tool changed)" in bumped["summary"]
    assert bumped["rows"] == ["summary:alpha", "summary:gamma"]


def test_a_settings_change_on_a_pinned_tool_still_reruns(tmp_path):
    mods, bucket = setup(tmp_path, TOOL, 3)
    step(bucket, mods, "summ.summarize")
    changed = step(bucket, mods, "summ.summarize(model='b')")
    assert changed["processed"] == 2
    assert "2 rerun (settings changed)" in changed["plan"] and "2 rerun (settings changed)" in changed["summary"]


def test_an_unpinned_tool_still_reruns_on_code_edits(tmp_path):
    mods, bucket = setup(tmp_path, TOOL, None)
    step(bucket, mods, "summ.summarize")
    write(mods / "summ.py", source(EDITED, None))
    edited = step(bucket, mods, "summ.summarize")
    assert edited["processed"] == 2 and "2 rerun (tool changed)" in edited["summary"]


def test_plan_says_when_a_pin_hides_code_edits(tmp_path):
    mods, bucket = setup(tmp_path, TOOL, 3)
    first = step(bucket, mods, "summ.summarize")
    assert not [n for n in first["notices"] if "pinned" in n]

    write(mods / "summ.py", source(EDITED, 3))
    again = step(bucket, mods, "summ.summarize")
    pinned = [n for n in again["notices"] if "pinned" in n]
    assert pinned == [pin_notice("summarize", 3, "tool body, PREFIX, shorten")]
    assert again["run_notices"] == again["notices"]

    # a run that adds a unit under the edited code keeps the notice: the other units still hold the old results
    in_new_process(f"""
        import json, laceleaf
        with laceleaf.open({str(bucket)!r}) as b:
            b.add_table("memos", [{{"id": 3, "memo": "epsilon"}}], key="id", mode="append")
        print(json.dumps(None))
    """)
    grown = step(bucket, mods, "summ.summarize")
    assert grown["processed"] == 1 and [n for n in grown["notices"] if "pinned" in n] == pinned

    write(mods / "summ.py", source(EDITED, 4))
    bumped = step(bucket, mods, "summ.summarize")
    assert not [n for n in bumped["notices"] if "pinned" in n]


RECIPE_TOOL = '''
import laceleaf

LABEL = {label!r}


@laceleaf.tool(columns={{"label": str}}, version={version!r})
def label(row):
    return {{"label": LABEL}}
'''


def test_a_recipe_with_a_pinned_tool_ignores_edits_until_the_version_moves(tmp_path):
    mods = tmp_path / "mods"
    mods.mkdir()
    write(mods / "labeler.py", RECIPE_TOOL.format(label="first", version=1))
    bucket = tmp_path / "bucket"
    first = in_new_process(f"""
        import json, laceleaf, labeler
        with laceleaf.open({str(bucket)!r}, create=True) as b:
            b.add_table("items", [{{"id": 1}}, {{"id": 2}}], key="id")
            b.define("labels", labeler.label, over="items")
            b.refresh()
            print(json.dumps(b.sql("SELECT label FROM labels").fetchall()))
    """, mods)
    assert first == [["first"], ["first"]]

    def reopen(define):
        return in_new_process(f"""
            import json, laceleaf, labeler
            from pr3_fakes import counts
            with laceleaf.open({str(bucket)!r}) as b:
                if {define!r}:
                    b.define("labels", labeler.label, over="items")
                plan = b.plan()
                b.refresh()
                print(json.dumps({{"plan": counts(plan), "rows": b.sql("SELECT label FROM labels").fetchall()}}))
        """, mods)

    write(mods / "labeler.py", RECIPE_TOOL.format(label="updated", version=1))
    for define in (False, True):   # imported from its portable record, and defined again in this process
        out = reopen(define)
        assert out == {"plan": "labels: 2 reused", "rows": [["first"], ["first"]]}

    write(mods / "labeler.py", RECIPE_TOOL.format(label="updated", version=2))
    out = reopen(True)
    assert "2 rerun (tool changed)" in out["plan"] and out["rows"] == [["updated"], ["updated"]]


PAIR = '''
import laceleaf


@laceleaf.tool(columns={{"summary": str}}, version=1)
def first(row):
    return {{"summary": "first"}}


@laceleaf.tool(columns={{"summary": str}}, version=1)
def second(row):
    return {{"summary": {second!r}}}
'''


def test_two_tools_pinned_at_the_same_version_keep_their_own_baselines(tmp_path):
    mods = tmp_path / "mods"
    mods.mkdir()
    write(mods / "pair.py", PAIR.format(second="second"))
    bucket = tmp_path / "bucket"

    def pinned_notices(script, create=False):
        return in_new_process(f"""
            import json, laceleaf, pair
            with laceleaf.open({str(bucket)!r}, create={create!r}) as b:
                if {create!r}:
                    b.add_table("memos", [{{"id": 1}}, {{"id": 2}}], key="id")
                {script}
                notices = {{name: [n for n in b.plan(getattr(pair, name), over="memos", into="summaries").notices
                                   if "pinned" in n] for name in ("first", "second")}}
                print(json.dumps(notices))
        """, mods)

    runs = 'b.run(pair.first, over="memos", into="summaries"); b.run(pair.second, over="memos", into="summaries")'
    assert pinned_notices(runs, create=True) == {"first": [], "second": []}

    write(mods / "pair.py", PAIR.format(second="edited"))
    assert pinned_notices("pass") == {
        "first": [],
        "second": [pin_notice("second", 1, "tool body")],
    }


def test_the_pin_notice_says_only_that_the_code_differs_until_the_version_changes(tmp_path):
    mods, bucket = setup(tmp_path, TOOL, 1)
    step(bucket, mods, "summ.summarize")
    write(mods / "summ.py", source(EDITED, 1))
    for row in (1, 2):   # each row recomputes with the edited code, in its own filtered run
        redone = step(bucket, mods, "summ.summarize(model='b')", over=f"SELECT * FROM memos WHERE id = {row}")
        assert redone["processed"] == 1
    notice = pin_notice("summarize", 1, "tool body, PREFIX, shorten")
    for _ in range(2):
        again = step(bucket, mods, "summ.summarize(model='b')")
        assert again["reused"] == 2 and again["rows"] == ["summary:alpha", "summary:gamma"]
        assert [n for n in again["notices"] if "pinned" in n] == [notice]


def test_a_bundled_tool_still_reruns_when_its_code_changes(b, tmp_path, monkeypatch):
    import laceleaf_tools
    ocr = importlib.import_module("laceleaf_tools.pdfs.ocr")
    from conftest import make_pdf

    def engine(_image):
        return [{"text": "TEXT", "x0": 0.1, "y0": 0.1, "x1": 0.9, "y1": 0.2}]

    b.add_files("scans", [make_pdf(tmp_path / "scan.pdf", [""])])
    laceleaf_tools.register_ocr_engine("pin_test_engine", engine, version="1")
    try:
        tool = laceleaf_tools.ocr_pages(engine="pin_test_engine")
        assert b.pages("scans").run(tool, into="ocr").summary.processed == 1
        original = ocr._validate_lines

        def edited(*args, **kwargs):
            return original(*args, **kwargs)

        edited.__module__ = ocr.__name__
        monkeypatch.setattr(ocr, "_validate_lines", edited)
        plan = b.pages("scans").plan(tool, into="ocr")
    finally:
        laceleaf_tools.unregister_ocr_engine("pin_test_engine")
    assert plan.to_run == 1 and plan.rerun == {"tool changed": 1}
    assert not [n for n in plan.notices if "pinned" in n]


def test_an_empty_version_is_refused():
    import pytest

    import laceleaf

    for blank in ("", "  "):
        with pytest.raises(laceleaf.LaceleafError) as exc:
            laceleaf.tool(columns={"x": str}, version=blank)
        assert exc.value.code == "invalid_argument"


MANY = '''
import laceleaf

{constants}

TOKENS = [lambda: None]   # a mutable global laceleaf cannot hash: unpinned, it warns


@laceleaf.tool(columns={{"n": int}}, version=1)
def count(row):
    TOKENS.append(1)
    return {{"n": {total}}}
'''


def many(value):
    names = [f"C{i:02}" for i in range(12)]
    return MANY.format(constants="\n".join(f"{n} = {value}" for n in names), total=" + ".join(names))


def test_the_pin_notice_lists_ten_parts_and_skips_the_mutable_global_warning(tmp_path):
    mods = tmp_path / "mods"
    mods.mkdir()
    write(mods / "counter.py", many(1))
    bucket = tmp_path / "bucket"
    script = f"""
        import json, laceleaf, counter
        with laceleaf.open({str(bucket)!r}, create=True) as b:
            b.add_table("memos", [{{"id": 1}}], key="id")
            s = b.run(counter.count, over="memos", into="counts").summary
            print(json.dumps(s.notices))
    """
    assert in_new_process(script, mods) == []
    write(mods / "counter.py", many(2))
    assert in_new_process(script, mods) == [
        pin_notice("count", 1, "C00, C01, C02, C03, C04, C05, C06, C07, C08, C09, and 2 more")]
