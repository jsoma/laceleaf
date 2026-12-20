"""What in a tool's own file counts as its code, so that an edit reruns it, and the notice that names the changed part."""
import importlib.util
import sys

import pyarrow as pa


def load(folder, tool):
    folder.mkdir(exist_ok=True)
    path = folder / "story.py"
    path.write_text(tool)
    spec = importlib.util.spec_from_file_location("story", path)
    module = sys.modules["story"] = importlib.util.module_from_spec(spec)
    exec(compile(tool, str(path), "exec"), module.__dict__)
    return module.refs


def changed(summary):
    return [n for n in summary.notices if "has changed" in n]


def test_mutable_module_accumulator_named_on_second_run(b, tmp_path):
    src = '''
import laceleaf

TOKEN_COUNTS = []


@laceleaf.tool(columns={"n": int})
def refs(row):
    n = len(row["memo"].split())
    TOKEN_COUNTS.append(n)
    return {"n": n}
'''
    b.add_table("payments", pa.table({"id": [1, 2], "memo": ["one two", "three four five"]}), key="id")
    fn = load(tmp_path / "code", tool=src)
    assert b.run(fn, over="payments", into="counts").summary.processed == 2

    again = b.run(fn, over="payments", into="counts").summary   # the list it appends to is part of its code
    assert again.processed == 2
    assert "(TOKEN_COUNTS)" in changed(again)[0] and "tool body" not in changed(again)[0]


DISPATCH = '''
import laceleaf


def _upper(text):
    return text.upper()


FINDERS = {"x": _upper}


@laceleaf.tool(columns={"out": str})
def refs(row):
    return {"out": FINDERS["x"](row["memo"])}
'''


def test_dispatch_helper_edit_requires_a_version_bump(b, tmp_path):
    b.add_table("payments", [{"id": 1, "memo": "ABC"}], key="id")
    source = DISPATCH.replace("@laceleaf.tool(", "@laceleaf.tool(version=1, ")
    edited = source.replace("text.upper()", "text.lower()")
    assert b.run(load(tmp_path / "one", tool=source), over="payments", into="outs").summary.processed == 1
    assert _code_of(tmp_path / "original", source) == _code_of(tmp_path / "edited", edited)
    assert b.run(load(tmp_path / "two", tool=edited), over="payments", into="outs").summary.reused == 1
    bumped = edited.replace("version=1", "version=2")
    assert b.run(load(tmp_path / "three", tool=bumped), over="payments", into="outs").summary.processed == 1
    assert b.sql("SELECT out FROM outs").fetchall() == [("abc",)]


def _code_of(folder, source):
    from laceleaf.core.spec import _code_fingerprint_parts
    return _code_fingerprint_parts(load(folder, tool=source))[0]


MIXED = '''
import laceleaf


def _helper(text):
    return text + "_v1"


MIXED = {"client": object(), "fn": _helper}


@laceleaf.tool(columns={"out": str})
def refs(row):
    return {"out": _helper(row["memo"]) if MIXED else ""}
'''


def test_an_unsupported_value_in_a_table_does_not_hide_a_directly_called_helper(tmp_path):
    assert _code_of(tmp_path / "a", MIXED) != _code_of(tmp_path / "b", MIXED.replace('"_v1"', '"_v2"'))


SHARED = '''
import laceleaf


def _shared(text):
    return text.strip()


def _a(text):
    return _shared(text).upper()


def _b(text):
    return _shared(text).lower()


HELPERS = {_a, _b}


@laceleaf.tool(columns={"n": int})
def refs(row):
    return {"n": len(HELPERS)}
'''


def test_a_set_of_helpers_fingerprints_the_same_on_every_load(tmp_path):
    codes = {_code_of(tmp_path / f"load{i}", SHARED) for i in range(20)}
    assert len(codes) == 1
    assert _code_of(tmp_path / "edit", SHARED.replace(".strip()", ".rstrip()")) in codes


CYCLE = '''
import laceleaf


class Handler:
    def run(self, text):
        return DISPATCH["a"]


DISPATCH = {"a": Handler}


@laceleaf.tool(columns={"out": str})
def refs(row):
    return {"out": DISPATCH["a"].__name__}
'''


def test_a_class_in_a_table_that_refers_back_to_the_table(tmp_path):
    assert _code_of(tmp_path / "a", CYCLE) == _code_of(tmp_path / "b", CYCLE)


NESTED = '''
import laceleaf


def _upper(text):
    return text.upper()


TABLE = {"fn": _upper, "priority": {"a": "1-", "b": "2-"}}


@laceleaf.tool(columns={"out": str})
def refs(row):
    return {"out": next(iter(TABLE["priority"].values())) + TABLE["fn"](row["memo"])}
'''


def test_dispatch_table_order_is_outside_the_fingerprint(tmp_path):
    swapped = NESTED.replace('{"a": "1-", "b": "2-"}', '{"b": "2-", "a": "1-"}')
    assert _code_of(tmp_path / "a", NESTED) == _code_of(tmp_path / "b", swapped)
    assert _code_of(tmp_path / "c", NESTED) == _code_of(tmp_path / "d", NESTED)


LAZY = '''
import laceleaf

_client = None


def _find(text):
    global _client
    if _client is None:
        _client = object()
    return text.upper()


FINDERS = {"x": _find}


@laceleaf.tool(columns={"out": str})
def refs(row):
    return {"out": FINDERS["x"](row["memo"])}
'''


def test_a_global_written_by_a_helper_in_a_table_does_not_rerun_the_tool(b, tmp_path):
    b.add_table("payments", pa.table({"id": [1, 2], "memo": ["a", "b"]}), key="id")
    tool = load(tmp_path / "v1", tool=LAZY)
    assert b.run(tool, over="payments", into="outs").summary.processed == 2
    again = b.run(tool, over="payments", into="outs").summary
    assert (again.processed, again.reused) == (0, 2)
