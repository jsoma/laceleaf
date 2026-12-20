"""Tests for B1 (exclude STORE_GLOBAL/DELETE_GLOBAL state from tool identity) and R2 (bare @laceleaf.tool columns={} hint)."""
import importlib.util
import sys
from pathlib import Path

import pyarrow as pa
import pytest

import laceleaf


def _load_mod(folder: Path, name: str, source: str):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.py"
    path.write_text(source)
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    exec(compile(source, str(path), "exec"), mod.__dict__)
    return mod


def test_b1_direct_global_counter_reuses_and_runs_only_new_rows(b: laceleaf.Bucket, tmp_path: Path) -> None:
    b.add_table("items", pa.table({"id": [1, 2, 3], "txt": ["a", "b", "c"]}), key="id")
    src = """
import laceleaf

calls = 0

@laceleaf.tool(columns={"out": str})
def tag(row):
    global calls
    calls += 1
    return {"out": row["txt"].upper()}
"""
    mod = _load_mod(tmp_path / "m_direct", "f3_b1_direct", src)

    s1 = b.run(mod.tag, over="items", into="tagged").summary
    assert (s1.processed, s1.reused) == (3, 0)
    assert mod.calls == 3

    p2 = b.plan(mod.tag, over="items", into="tagged")
    assert (p2.to_run, p2.reused) == (0, 3)
    assert p2.rerun == {}

    s2 = b.run(mod.tag, over="items", into="tagged").summary
    assert (s2.processed, s2.reused) == (0, 3)
    assert s2.rerun == {}
    assert mod.calls == 3

    # Adding a 4th row processes only the new row and reuses the existing 3.
    b.add_table("items", pa.table({"id": [4], "txt": ["d"]}), key="id")
    s3 = b.run(mod.tag, over="items", into="tagged").summary
    assert (s3.processed, s3.reused) == (1, 3)
    assert s3.rerun == {}
    assert mod.calls == 4


def test_b1_helper_nested_method_and_delete_global_reuse(b: laceleaf.Bucket, tmp_path: Path) -> None:
    b.add_table("items", pa.table({"id": [1, 2, 3], "txt": ["a", "b", "c"]}), key="id")
    src = """
import laceleaf

helper_calls = 0
method_calls = 0
inner_calls = 0
scratch = "init"


def _bump():
    global helper_calls
    helper_calls += 1


class Tracker:
    def record(self):
        global method_calls
        method_calls += 1


@laceleaf.tool(columns={"out": str})
def tag(row):
    global scratch
    _bump()
    Tracker().record()

    def _inner():
        global inner_calls
        inner_calls += 1

    _inner()
    scratch = row["txt"]
    del scratch
    return {"out": row["txt"].upper()}
"""
    mod = _load_mod(tmp_path / "m_helper", "f3_b1_helper", src)

    s1 = b.run(mod.tag, over="items", into="tagged").summary
    assert (s1.processed, s1.reused) == (3, 0)
    assert (mod.helper_calls, mod.method_calls, mod.inner_calls) == (3, 3, 3)
    assert not hasattr(mod, "scratch")

    p2 = b.plan(mod.tag, over="items", into="tagged")
    assert (p2.to_run, p2.reused) == (0, 3)
    assert p2.rerun == {}

    s2 = b.run(mod.tag, over="items", into="tagged").summary
    assert (s2.processed, s2.reused) == (0, 3)
    assert (mod.helper_calls, mod.method_calls, mod.inner_calls) == (3, 3, 3)


def test_b1_readonly_policy_constant_and_dict_edits_still_rerun(b: laceleaf.Bucket, tmp_path: Path) -> None:
    b.add_table("items", pa.table({"id": [1, 2, 3], "txt": ["a", "b", "c"]}), key="id")
    base_src = """
import laceleaf

THRESHOLD = 0.8
RULES = {"a": 1}
TAGS = ["x"]
calls = 0

@laceleaf.tool(columns={"out": str})
def classify(row):
    global calls
    calls += 1
    tag = TAGS[0]
    weight = RULES.get(row["txt"], 0)
    return {"out": f"{tag}:{weight}:{THRESHOLD}"}
"""
    mod0 = _load_mod(tmp_path / "m_policy", "f3_b1_policy", base_src)
    assert b.run(mod0.classify, over="items", into="out").summary.processed == 3
    assert b.run(mod0.classify, over="items", into="out").summary.reused == 3

    for old, new, expected_name in [
        ("THRESHOLD = 0.8", "THRESHOLD = 0.9", "(THRESHOLD)"),
        ('RULES = {"a": 1}', 'RULES = {"a": 2}', "(RULES)"),
        ('TAGS = ["x"]', 'TAGS = ["x", "y"]', "(TAGS)"),
    ]:
        # Reset back to base first so each edit is tested cleanly.
        b.run(_load_mod(tmp_path / "m_policy", "f3_b1_policy", base_src).classify, over="items", into="out")
        edited_mod = _load_mod(tmp_path / "m_policy", "f3_b1_policy", base_src.replace(old, new))
        p = b.plan(edited_mod.classify, over="items", into="out")
        s = b.run(edited_mod.classify, over="items", into="out").summary
        assert (p.to_run, s.processed) == (3, 3)
        assert p.rerun == {"tool changed": 3}
        assert s.rerun == {"tool changed": 3}
        assert any(expected_name in notice for notice in p.notices)
        assert any(expected_name in notice for notice in s.notices)


def test_b1_reopen_bucket_reuses_and_reconfigured_settings_reruns(tmp_path: Path) -> None:
    bucket_path = tmp_path / "reopen_bucket"
    src = """
import laceleaf

calls = 0

@laceleaf.tool(columns={"out": str})
def label(row, *, prefix: str = "a"):
    global calls
    calls += 1
    return {"out": f"{prefix}:{row['txt']}"}
"""
    mod = _load_mod(tmp_path / "m_reopen", "f3_b1_reopen", src)

    with laceleaf.open(bucket_path, create=True) as b1:
        b1.add_table("items", pa.table({"id": [1, 2, 3], "txt": ["x", "y", "z"]}), key="id")
        s1 = b1.run(mod.label(prefix="a"), over="items", into="labeled").summary
        assert (s1.processed, s1.reused) == (3, 0)
        assert mod.calls == 3

    # Reopen bucket with the same in-process tool (calls == 3) -> reuses cleanly.
    with laceleaf.open(bucket_path) as b_same:
        s_same = b_same.run(mod.label(prefix="a"), over="items", into="labeled").summary
        assert (s_same.processed, s_same.reused) == (0, 3)
        assert mod.calls == 3

    # Reopen bucket with a freshly reloaded module (calls == 0) -> reuses cleanly.
    mod_reloaded = _load_mod(tmp_path / "m_reopen", "f3_b1_reopen", src)
    assert mod_reloaded.calls == 0
    with laceleaf.open(bucket_path) as b2:
        s_reopen = b2.run(mod_reloaded.label(prefix="a"), over="items", into="labeled").summary
        assert (s_reopen.processed, s_reopen.reused) == (0, 3)
        assert mod_reloaded.calls == 0

        # Reconfiguring with a different setting triggers settings changed.
        p_cfg = b2.plan(mod_reloaded.label(prefix="b"), over="items", into="labeled")
        assert p_cfg.to_run == 3 and p_cfg.rerun == {"settings changed": 3}
        s_cfg = b2.run(mod_reloaded.label(prefix="b"), over="items", into="labeled").summary
        assert s_cfg.processed == 3 and s_cfg.rerun == {"settings changed": 3}
        assert mod_reloaded.calls == 3


def test_b1_written_counter_used_in_return_value_and_across_helpers(b: laceleaf.Bucket, tmp_path: Path) -> None:
    b.add_table("items", pa.table({"id": [1, 2, 3], "txt": ["a", "b", "c"]}), key="id")
    src = """
import laceleaf

direct_n = 0
helper_n = 0
tool_n = 0


def _bump_shared():
    global helper_n
    helper_n += 1


def _read_tool_n(txt):
    return f"{txt}:{tool_n}"


@laceleaf.tool(columns={"out": str, "seq": int})
def direct_return(row):
    global direct_n
    direct_n += 1
    return {"out": row["txt"], "seq": direct_n}


@laceleaf.tool(columns={"out": str, "seq": int})
def helper_written_tool_read(row):
    _bump_shared()
    return {"out": row["txt"], "seq": helper_n}


@laceleaf.tool(columns={"out": str})
def tool_written_helper_read(row):
    global tool_n
    tool_n += 1
    return {"out": _read_tool_n(row["txt"])}
"""
    mod = _load_mod(tmp_path / "m_return", "f3_b1_return", src)

    for fn, layer in [
        (mod.direct_return, "l_direct"),
        (mod.helper_written_tool_read, "l_helper_write"),
        (mod.tool_written_helper_read, "l_tool_write"),
    ]:
        s1 = b.run(fn, over="items", into=layer).summary
        assert (s1.processed, s1.reused) == (3, 0)
        p2 = b.plan(fn, over="items", into=layer)
        assert (p2.to_run, p2.reused) == (0, 3)
        s2 = b.run(fn, over="items", into=layer).summary
        assert (s2.processed, s2.reused) == (0, 3)


def test_b1_mutable_dict_list_set_read_warning(b: laceleaf.Bucket, tmp_path: Path) -> None:
    b.add_table("items", pa.table({"id": [1, 2], "txt": ["a", "b"]}), key="id")
    src = """
import laceleaf

SEEN_LIST = []
SEEN_SET = set()
OBJ_CACHE = {"client": object()}


@laceleaf.tool(columns={"out": str})
def mut_list_tool(row):
    SEEN_LIST.append(row["txt"])
    SEEN_SET.add(row["txt"])
    return {"out": row["txt"]}


@laceleaf.tool(columns={"out": str})
def unhashable_dict_tool(row):
    _ = OBJ_CACHE["client"]
    return {"out": row["txt"]}
"""
    mod = _load_mod(tmp_path / "m_mut", "f3_b1_mut", src)

    # Mutating a module-level list/set without STORE_GLOBAL still reruns and warns on plan.notices.
    assert b.run(mod.mut_list_tool, over="items", into="mut_out").summary.processed == 2
    p_mut = b.plan(mod.mut_list_tool, over="items", into="mut_out")
    assert p_mut.to_run == 2
    assert any(
        "mutable" in notice.lower() and "SEEN_LIST" in notice and "SEEN_SET" in notice
        for notice in p_mut.notices
    )

    # Reading an unhashable mutable dict emits a warning immediately in plan.notices.
    p_dict = b.plan(mod.unhashable_dict_tool, over="items", into="dict_out")
    assert any("mutable" in notice.lower() and "OBJ_CACHE" in notice for notice in p_dict.notices)


def test_r2_bare_tool_error_mentions_empty_columns_and_citation_only_succeeds(b: laceleaf.Bucket) -> None:
    b.add_table("items", pa.table({"id": [1, 2, 3], "txt": ["alpha", "beta", "gamma"]}), key="id")

    @laceleaf.tool
    def bare_tool(row):
        return [{"cite": row.cite(row["txt"], field="txt")}]

    with pytest.raises(laceleaf.LaceleafError) as exc:
        b.run(bare_tool, over="items", into="bare_out")
    assert exc.value.code == "columns_required"
    assert "columns={}" in str(exc.value)

    @laceleaf.tool(columns={})
    def cite_only(row):
        return [{"cite": row.cite(row["txt"], field="txt")}]

    s1 = b.run(cite_only, over="items", into="cites_only").summary
    assert (s1.processed, s1.with_results, s1.failed) == (3, 3, 0)

    rows = b.sql(
        "SELECT i.txt, c.cite FROM cites_only c JOIN items i ON i.unit_ref = c.input_unit_ref ORDER BY i.id"
    ).fetchall()
    assert len(rows) == 3
    for expected_txt, cite_ref in rows:
        ev = b.read(cite_ref)
        assert ev.quote == expected_txt

    s2 = b.run(cite_only, over="items", into="cites_only").summary
    assert (s2.processed, s2.reused) == (0, 3)


def test_b1_cross_module_imported_method_does_not_suppress_same_name_policy(
    b: laceleaf.Bucket, tmp_path: Path
) -> None:
    b.add_table("items", pa.table({"id": [1], "txt": ["a"]}), key="id")

    metric_src = """
THRESHOLD = 0


def bump():
    global THRESHOLD
    THRESHOLD += 1
"""
    policy_src_v1 = """
import laceleaf
from f3_b1_metric import bump

THRESHOLD = 10


class Meter:
    tick = staticmethod(bump)


@laceleaf.tool(columns={"out": int})
def score(row):
    Meter.tick()
    return {"out": THRESHOLD}
"""
    mod_dir = tmp_path / "m_two_mod"
    metric_mod = _load_mod(mod_dir, "f3_b1_metric", metric_src)
    policy_v1 = _load_mod(mod_dir, "f3_b1_policy_mod", policy_src_v1)

    s1 = b.run(policy_v1.score, over="items", into="scores").summary
    assert (s1.processed, s1.reused) == (1, 0)
    assert metric_mod.THRESHOLD == 1
    assert b.sql("SELECT out FROM scores").fetchall() == [(10,)]

    # Unchanged policy with incremented metric.THRESHOLD reuses cleanly.
    p_reuse = b.plan(policy_v1.score, over="items", into="scores")
    assert (p_reuse.to_run, p_reuse.reused) == (0, 1)
    assert p_reuse.rerun == {}
    s_reuse = b.run(policy_v1.score, over="items", into="scores").summary
    assert (s_reuse.processed, s_reuse.reused) == (0, 1)
    assert metric_mod.THRESHOLD == 1

    # Editing policy.THRESHOLD from 10 to 20 must invalidate and rerun.
    policy_v2 = _load_mod(
        mod_dir,
        "f3_b1_policy_mod",
        policy_src_v1.replace("THRESHOLD = 10", "THRESHOLD = 20"),
    )
    p_edit = b.plan(policy_v2.score, over="items", into="scores")
    assert (p_edit.to_run, p_edit.reused) == (1, 0)
    assert p_edit.rerun == {"tool changed": 1}
    assert any("(THRESHOLD)" in notice for notice in p_edit.notices)

    s_edit = b.run(policy_v2.score, over="items", into="scores").summary
    assert (s_edit.processed, s_edit.reused) == (1, 0)
    assert s_edit.rerun == {"tool changed": 1}
    assert b.sql("SELECT out FROM scores").fetchall() == [(20,)]
    assert metric_mod.THRESHOLD == 2

    # Symmetric same-module check: staticmethod helper in the SAME globals namespace still excludes THRESHOLD.
    same_src = """
import laceleaf

THRESHOLD = 0


def _bump():
    global THRESHOLD
    THRESHOLD += 1


class SameMeter:
    tick = staticmethod(_bump)


@laceleaf.tool(columns={"out": int})
def same_score(row):
    SameMeter.tick()
    return {"out": THRESHOLD}
"""
    same_mod = _load_mod(mod_dir, "f3_b1_same_ns", same_src)
    assert b.run(same_mod.same_score, over="items", into="same_scores").summary.processed == 1
    assert same_mod.THRESHOLD == 1
    p_same = b.plan(same_mod.same_score, over="items", into="same_scores")
    assert (p_same.to_run, p_same.reused) == (0, 1)
    assert b.run(same_mod.same_score, over="items", into="same_scores").summary.reused == 1

