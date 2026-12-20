"""What a script sees when it prints: notices in `str()` of summaries and plans, refresh summaries and
`strict=`, and stage plans that say what they do not know yet."""
import pyarrow as pa
import pytest
from pr3_fakes import counts
from test_define_reference import CALLS, make_up, match_contract, parse, total_up

import laceleaf
from laceleaf.errors import LaceleafError


def _refs(b: laceleaf.Bucket) -> dict[int, str]:
    return {int(i): str(r) for i, r in b.sql("SELECT id, unit_ref FROM t ORDER BY id").fetchall()}


STOP_AT = [4]


@laceleaf.tool(columns={"v": int}, name="ocr")
def stopping(row):
    if row["id"] in STOP_AT:
        raise KeyboardInterrupt
    return {"v": row["id"] * 2}


@pytest.fixture
def interrupted(b):
    """A bucket whose last run of `ocr` died with the call for id 4 in flight, and that call's notice line."""
    STOP_AT[:] = [4]
    b.add_table("t", pa.table({"id": list(range(1, 9))}), key="id")
    with pytest.raises(KeyboardInterrupt):
        b.run(stopping, over="t", into="ocr")
    STOP_AT.clear()
    return b, f"notice: 1 call was interrupted last time (crash or kill): {_refs(b)[4]}"


# --- F1: notices print ---------------------------------------------------------------------------------------


def test_the_plan_and_summary_after_a_crash_print_the_notice(interrupted):
    b, line = interrupted
    plan = b.plan(stopping, over="t", into="ocr")
    assert line in str(plan).splitlines()
    assert plan._repr_html_().count("interrupted last time") == 1
    summary = b.run(stopping, over="t", into="ocr").summary
    assert line in str(summary).splitlines()
    assert summary._repr_html_().count("interrupted last time") == 1


def test_a_recipe_plan_prints_its_stage_notice(b):
    STOP_AT[:] = [2]
    b.add_table("t", pa.table({"id": [1, 2, 3]}), key="id")
    b.define("ocr", stopping, over="t")
    with pytest.raises(KeyboardInterrupt):
        b.refresh()
    STOP_AT.clear()
    lines = str(b.plan()).splitlines()
    assert lines[0].startswith("ocr: ")
    assert f"notice: 1 call was interrupted last time (crash or kill): {_refs(b)[2]}" in lines[1:]


@laceleaf.tool(columns={"v": int})
def stops_at_two(row):
    if row["id"] == 2:
        raise laceleaf.Stop("quota reached")
    return {"v": row["id"]}


def test_an_unsaved_run_prints_its_notice(b):
    b.add_table("t", pa.table({"id": [1, 2, 3]}), key="id")
    res = b.run(stops_at_two, over="t")
    assert "notice: stopped by the tool: quota reached" in str(res).splitlines()
    assert "notice: stopped by the tool: quota reached" in str(res.summary).splitlines()


# --- F2: refresh() returns each stage's summary, and takes strict= ------------------------------------------


@pytest.fixture
def ledger(b):
    CALLS.clear()
    b.add_table("payments", pa.table({"id": [1, 2], "memo": ["to: Acme Co", "to: Bolt"]}), key="id")
    b.add_table("contracts", pa.table({"cid": ["C1", "C2"], "name": ["Acme", "Bolt"]}), key="cid")
    b.add_table("contract_names", pa.table({"alias": ["Acme Co"], "name": ["Acme"]}), key="alias")
    b.define("parsed", parse, over="payments")
    b.define("matched", match_contract, over="payments", using="parsed", reference=["contracts", "contract_names"])
    first = b.refresh()
    assert str(first["matched"].summary).startswith("matched")
    b.add_table("contract_names", pa.table({"alias": ["Bolt"], "name": ["Acme"]}), key="alias")
    return b


def test_refresh_returns_each_stage_summary_with_its_rerun_reasons(ledger):
    out = ledger.refresh()
    assert out["parsed"].summary.reused == 2
    assert out["matched"].summary.rerun == {"reference changed": 2}
    assert "2 rerun (reference changed)" in str(out["matched"].summary)


def test_relation_and_project_refresh_carry_the_summary(ledger):
    rel = ledger["matched"].refresh()
    assert rel.summary.rerun == {"reference changed": 2}
    assert rel.fetchall() and ledger["matched"].refresh().summary.reused == 2

    p = ledger.project("desk")
    p.define("p2", parse, over="payments")
    assert str(p.refresh()["desk.p2"].summary).startswith("desk.p2: 2 processed")


def test_printed_refresh_summaries_name_the_recipe_not_its_layer(ledger):
    import re

    p = ledger.project("desk")
    p.define("p2", parse, over="payments")
    printed = [str(r.summary) for r in [*ledger.refresh().values(), *p.refresh().values(), ledger["matched"].refresh()]]
    assert {s.partition(":")[0] for s in printed} == {"parsed", "matched", "desk.p2"}, printed
    assert not any(re.search(r"_[0-9a-f]{16}\b", s) for s in printed), printed
    status_names = {r[0] for r in ledger.status().project("layer").fetchall()}
    assert {"parsed", "matched", "desk.p2"} <= status_names


FAIL_ON = [2]


@laceleaf.tool(columns={"v": int})
def flaky(row):
    if row["id"] in FAIL_ON:
        raise ValueError("bad row")
    return {"v": row["id"]}


@pytest.mark.parametrize("how", ["bucket", "project", "relation"])
def test_strict_refresh_raises_after_saving_what_finished(b, how):
    FAIL_ON[:] = [2]
    b.add_table("t", pa.table({"id": [1, 2, 3]}), key="id")
    p = b.project("desk")
    p.define("f", flaky, over="t")
    with pytest.raises(LaceleafError) as err:
        if how == "bucket":
            b.refresh(strict=True)
        elif how == "project":
            p.refresh(strict=True)
        else:
            p["f"].refresh(strict=True)
    assert "bad row" in str(err.value)
    states = dict(p.status().project("unit_ref, state").fetchall())
    assert states[_refs(b)[1]] == "done" and states[_refs(b)[2]] == "failed"
    FAIL_ON.clear()
    assert b.refresh(strict=True)["desk.f"].summary.failed == 0


def test_strict_refresh_does_not_run_a_stage_after_a_failed_one(b):
    FAIL_ON[:] = [2]
    CALLS.clear()
    b.add_table("pay", pa.table({"id": [1, 2, 3], "x": [1, 2, 3]}), key="id")
    b.define("f", flaky, over="pay")
    b.define("down", total_up, over="pay", reference="f")
    with pytest.raises(LaceleafError):
        b.refresh(strict=True)
    assert CALLS["total_up"] == 0
    FAIL_ON.clear()


# --- F3: stage plans --------------------------------------------------------------------------------------------


def test_a_stage_plan_has_rerun_and_a_pending_stage_has_no_count(b):
    b.add_table("pay", pa.table({"id": [1, 2, 3], "x": [1, 2, 3]}), key="id")
    b.define("up", make_up(1), over="pay")
    b.define("down", total_up, over="pay", reference="up")
    b.refresh()
    b.define("up", make_up(2), over="pay")
    plan = b.plan()
    assert plan["up"].rerun == {"tool changed": 3} and plan["up"].to_run == 3
    assert plan["down"].state == "pending" and plan["down"].pending == "up"
    assert (plan["down"].to_run, plan["down"].reused, plan["down"].to_remove, plan["down"].rerun) == (None,) * 4
    assert str(plan["down"]) == "down: pending up"


def test_a_stage_that_needs_its_tool_has_no_count(b, tmp_path):
    from pr3_fakes import in_new_process

    b.add_table("pay", pa.table({"id": [1, 2, 3], "x": [1, 2, 3]}), key="id")
    b.define("up", make_up(1), over="pay")
    b.close()
    out = in_new_process(f"""
        import json, laceleaf
        with laceleaf.open({str(tmp_path / 'bucket')!r}) as b:
            s = b.plan()["up"]
            print(json.dumps([s.state, s.to_run, s.rerun]))
    """)
    assert out == ["needs_tool", None, None]


@laceleaf.tool(columns={"v": int}, name="ocr")
def page_ocr(row):
    return {"v": row["id"]}


@pytest.fixture
def siblings(b):
    """`desk.ocr` over four pages, inherited by child projects alice and bob."""
    b.add_table("pages", pa.table({"id": [1, 2, 3, 4]}), key="id")
    desk = b.project("desk")
    desk.define("ocr", page_ocr, over="pages")
    desk.project("alice")
    desk.project("bob")
    return b


def test_inherited_siblings_refreshed_together_each_keep_their_summary(siblings):
    out = siblings.refresh("desk.alice.ocr", "desk.bob.ocr")
    assert list(out) == ["desk.alice.ocr", "desk.bob.ocr"]
    alice, bob = out["desk.alice.ocr"].summary, out["desk.bob.ocr"].summary
    assert (alice.layer, alice.processed, alice.reused) == ("desk.alice.ocr", 4, 0)
    assert (bob.layer, bob.processed, bob.reused) == ("desk.bob.ocr", 0, 4)


def test_an_inherited_relation_handle_refreshes_with_its_own_summary(siblings):
    s = siblings["desk.alice.ocr"].refresh().summary
    assert (s.layer, s.processed) == ("desk.alice.ocr", 4)
    s = siblings["desk.bob.ocr"].refresh().summary
    assert (s.layer, s.processed, s.reused) == ("desk.bob.ocr", 0, 4)


@laceleaf.tool(columns={"w": int})
def after_f(row):
    return {"w": 1}


def test_a_waiting_notice_names_the_upstream_recipe_not_its_layer(b):
    import re

    FAIL_ON[:] = [2]
    b.add_table("t", pa.table({"id": [1, 2, 3]}), key="id")
    b.define("u", flaky, over="t")
    b.define("d", after_f, over="t", using="u")
    plan_text = counts(b.plan())
    out = b.refresh()
    printed = [str(out["d"].summary), str(b.plan())]
    assert "notice: 1 unit(s) waiting: u has no finished, up-to-date result for them yet" in printed[0].splitlines()
    assert not any(re.search(r"_[0-9a-f]{16}\b", s) for s in [plan_text, *printed]), printed
    FAIL_ON.clear()


# --- A failed run prints why the first unit failed -------------------------------------------------------------


@laceleaf.tool(columns={"v": int})
def no_backend(row):
    if row["id"] == 3:
        raise ValueError("bad row")
    raise ModuleNotFoundError("No module named 'litellm'")


def test_a_saved_run_with_failures_prints_the_first_reason(b):
    b.add_table("t", pa.table({"id": [1, 2, 3]}), key="id")
    lines = str(b.run(no_backend, over="t", into="v").summary).splitlines()
    assert lines[1] == "first failure: ModuleNotFoundError: No module named 'litellm' (2 of 3 failed units; see b.errors())"


def test_an_unsaved_run_with_failures_prints_the_first_reason(b):
    b.add_table("t", pa.table({"id": [1, 2]}), key="id")
    res = b.run(no_backend, over="t")
    line = "first failure: ModuleNotFoundError: No module named 'litellm' (2 units; see .failures)"
    assert line in str(res).splitlines()
    assert line in str(res.summary).splitlines()


def test_a_run_without_failures_prints_no_failure_line(b):
    b.add_table("t", pa.table({"id": [1]}), key="id")
    FAIL_ON.clear()
    assert "first failure" not in str(b.run(flaky, over="t", into="v").summary)


