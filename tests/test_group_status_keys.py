import pytest

import laceleaf


@pytest.mark.parametrize("computed", [False, True])
def test_first_attempt_keys_survive_reopen(tmp_path, computed):
    path = tmp_path / "bucket"
    with laceleaf.open(path, create=True) as b:
        b.add_table("items", [{"id": i, "region": region} for i, region in enumerate(["north", None, "west"])], key="id")
        source = b.sql("SELECT unit_ref, id + 10 AS id, upper(region) AS region FROM items") if computed else b["items"]

        @laceleaf.tool(input="selection", columns={"n": int})
        def count(group):
            if group.keys["region"] is None:
                raise ValueError("missing region")
            return [] if group.keys["region"].lower() == "west" else {"n": len(group)}

        source.per("id", "region").run(count, into="counts")
    with laceleaf.open(path) as b:
        rows = b.sql("SELECT id, region, state FROM counts_status ORDER BY id").fetchall()
        start = 10 if computed else 0
        assert rows == [(start, "NORTH" if computed else "north", "done"), (start + 1, None, "failed"),
                        (start + 2, "WEST" if computed else "west", "nothing_found")]


def test_failed_retry_blocks_consumers_until_recovery(b):
    b.add_table("items", [{"id": 1}], key="id")

    @laceleaf.tool(columns={"v": int})
    def value(row, fail=False):
        if fail:
            raise ValueError("retry failed")
        return {"v": 1}

    b["items"].run(value, into="values_")
    b["items"].run(value, into="consumer", using=["values_"])
    b["items"].run(value(fail=True), into="values_")
    assert b["values_"].project("v").fetchall() == [(1,)]
    assert b.errors().project("layer, state, group_keys").fetchall() == [("values_", "out_of_date", None)]
    assert b["consumer_status"].project("state").fetchall() == [("out_of_date",)]
    assert b["items"].plan(value, into="consumer", using=["values_"]).waiting == 1
    assert b["items"].run(value, into="values_").summary.processed == 1
    assert b.errors().fetchall() == []
    assert b["consumer_status"].project("state").fetchall() == [("done",)]


def test_waiting_group_has_key_before_first_attempt(b):
    b.add_table("items", [{"id": 1, "state": "ME"}, {"id": 2, "state": "NY"}], key="id")

    @laceleaf.tool(columns={"v": int})
    def value(row):
        return {"v": 1}

    @laceleaf.tool(input="selection", columns={"n": int})
    def count(group):
        return {"n": len(group)}

    b["items"].filter("id = 1").run(value, into="prepared")
    b["items"].per("state").run(count, using=["prepared"], into="counts")
    assert b.sql("SELECT state_1, state FROM counts_status ORDER BY state_1").fetchall() == [
        ("ME", "done"), ("NY", "waiting")
    ]


def test_group_diagnostics_match_the_failed_call(b):
    import json

    items = b.add_table("items", [{"id": 1, "state": "ME", "zone": None},
                                  {"id": 2, "state": "NY", "zone": "east"}], key="id")

    @laceleaf.tool(input="selection", columns={"n": int})
    def count(group):
        raise ValueError("bad input")

    groups = items.per("state", "zone")
    preview = groups.run(count)
    saved = groups.run(count, into="counts")
    for rel in (preview, saved):
        assert any('"state": "ME"' in message and '"zone": null' in message
                   for _, message in rel.summary.failures)
    for rel in (b.status(), b.errors()):
        rows = rel.filter("layer = 'counts'").project("unit_ref, group_keys").fetchall()
        assert {ref for ref, _ in rows} == {ref for ref, _ in saved.summary.failures}
        assert sorted((g["state"], g["zone"]) for _, raw in rows if (g := json.loads(raw))) == [
            ("ME", None), ("NY", "east")]


def test_concurrent_group_diagnostics(b):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    items = b.add_table("items", [{"id": 1, "state": "ME"}], key="id")

    @laceleaf.tool(input="selection", columns={"n": int})
    def failed(group):
        raise ValueError("failed group")

    items.per("state").run(failed, into="counts")
    ready = Barrier(6)

    def read(i):
        ready.wait(timeout=10)
        for _ in range(8):
            rel = b.errors() if i % 2 else b.status()
            assert rel.project("group_keys").fetchall() == [('{"state":"ME"}',)]

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(read, range(6)))
