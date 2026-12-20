"""Saving a run a preview already made: units the preview answered are saved from it, without calling the tool again."""

import pyarrow as pa
import pytest

import laceleaf


def _items(b, n):
    b.add_table("items", pa.table({"id": list(range(n)), "label": [f"item-{i}" for i in range(n)]}), key="id")


def test_saving_a_preview_makes_no_new_calls_and_keeps_its_usage(b):
    _items(b, 3)
    calls = []

    @laceleaf.tool(columns={"v": int})
    def tool(row):
        calls.append(row["id"])
        laceleaf.report_usage("local/m", tokens_in=row["id"] + 1, tokens_out=2)
        return {"v": row["id"] * 2, "cite": row.cite(row["label"], field="label")}

    preview = b["items"].run(tool)
    assert sorted(calls) == [0, 1, 2] and preview.summary.usage
    calls.clear()
    saved = b["items"].run(tool, into="out").summary
    assert calls == []
    assert (saved.processed, saved.reused_from_preview, saved.reused, saved.failed) == (0, 3, 3, 0)
    assert "3 reused (3 from preview)" in str(saved) and "3 reused (3 from preview)" in saved._repr_html_()
    assert saved.usage == {}
    assert b.sql("SELECT i.id, o.v FROM out o JOIN items i ON i.unit_ref = o.input_unit_ref ORDER BY 1").fetchall() \
        == [(0, 0), (1, 2), (2, 4)]
    assert sorted(b.sql("SELECT tokens_in FROM out_status").fetchall()) == [(1,), (2,), (3,)]
    assert sorted(b.read(c).quote for c, in b.sql("SELECT cite FROM out").fetchall()) == ["item-0", "item-1", "item-2"]


@pytest.mark.parametrize("batch,parallel", [(2, 1), (None, 2)])
def test_a_partial_preview_calls_only_the_units_it_did_not_answer(b, batch, parallel):
    _items(b, 5)
    calls = []

    @laceleaf.tool(columns={"v": int})
    def tool(batch_or_row):
        units = list(batch_or_row) if isinstance(batch_or_row, laceleaf.Batch) else [batch_or_row]
        calls.extend(u["id"] for u in units)
        out = [u.result(v=u["id"]) for u in units] if isinstance(batch_or_row, laceleaf.Batch) else {"v": units[0]["id"]}
        return out

    preview = b.run(tool, over=b["items"].filter("id IN (1, 3)"), batch=batch)
    assert sorted(calls) == [1, 3]
    calls.clear()
    saved = b.run(tool, over="items", into="out", batch=batch, parallel=parallel).summary
    assert sorted(calls) == [0, 2, 4]
    assert (saved.processed, saved.reused_from_preview) == (3, 2)
    assert sorted(v for v, in b.sql("SELECT v FROM out").fetchall()) == [0, 1, 2, 3, 4]
    del preview


def test_a_changed_tool_does_not_reuse_the_preview(b):
    _items(b, 2)

    @laceleaf.tool(columns={"v": int}, name="t", version=1)
    def first(row):
        return {"v": 1}

    @laceleaf.tool(columns={"v": int}, name="t", version=2)
    def second(row):
        return {"v": 2}

    b["items"].run(first)
    saved = b["items"].run(second, into="out").summary
    assert (saved.processed, saved.reused_from_preview) == (2, 0)
    assert b.sql("SELECT DISTINCT v FROM out").fetchall() == [(2,)]


def test_a_using_run_saves_its_preview(b):
    _items(b, 3)
    calls = []

    @laceleaf.tool(columns={"base": int})
    def stage1(row):
        return {"base": row["id"] + 1}

    @laceleaf.tool(columns={"double": int})
    def stage2(row):
        calls.append(row["id"])
        return {"double": row.using["s1"][0]["base"] * 2}

    b.run(stage1, over="items", into="s1")
    preview = b.run(stage2, over="items", using=["s1"])
    assert len(calls) == 3
    calls.clear()
    saved = b.run(stage2, over="items", into="s2", using=["s1"]).summary
    assert calls == []
    assert saved.reused_from_preview == 3
    assert sorted(v for v, in b.sql("SELECT double FROM s2").fetchall()) == [2, 4, 6]
    del preview


def test_reuse_false_calls_the_tool_even_after_a_preview(b):
    _items(b, 2)
    calls = []

    @laceleaf.tool(columns={"v": int})
    def tool(row):
        calls.append(row["id"])
        return {"v": 1}

    b["items"].run(tool)
    calls.clear()
    saved = b["items"].run(tool, into="out", reuse=False).summary
    assert sorted(calls) == [0, 1]
    assert (saved.processed, saved.reused_from_preview) == (2, 0)


@pytest.mark.parametrize("strict", [True, False])
def test_a_failing_miss_batched_with_a_hit_is_called_once(b, strict):
    """Codex #8715: a batch of one preview hit and one failing miss calls the miss once; strict raises, and
    otherwise the hit is saved from the preview and the miss fails alone."""
    _items(b, 2)
    calls = []

    @laceleaf.tool(columns={"v": int})
    def tool(batch):
        ids = [u["id"] for u in batch]
        calls.append(ids)
        if ids == [1] and len(calls) == 1:   # fails on its first call only: a retry would hide it
            raise RuntimeError("boom")
        for u in batch:
            laceleaf.report_usage("local/m", tokens_in=1, unit=u)
        return [u.result(v=u["id"]) for u in batch]

    b.run(tool, over=b["items"].filter("id = 0"), batch=2)
    calls.clear()
    if strict:
        with pytest.raises(laceleaf.LaceleafError):
            b.run(tool, over="items", into="out", batch=2, strict=True)
        assert calls == [[1]]
        return
    s = b.run(tool, over="items", into="out", batch=2, strict=False).summary
    assert calls == [[1]]
    assert (s.reused_from_preview, s.processed, s.failed, s.usage) == (1, 1, 1, {})
    assert b.sql("SELECT v FROM out").fetchall() == [(0,)]
    assert b.sql("SELECT tokens_in FROM out_status WHERE state = 'done'").fetchall() == [(1,)]


@pytest.mark.parametrize("warm,failing", [(0, 1), (1, 0)])
def test_a_strict_save_stops_at_the_first_failure_in_selection_order(b, warm, failing):
    """Codex #8730: with the preview row before or after the failing miss, a strict save publishes nothing past the
    first failure in selection order, and calls the miss once."""
    _items(b, 2)
    calls = []

    @laceleaf.tool(columns={"v": int})
    def tool(batch):
        ids = [u["id"] for u in batch]
        calls.append(ids)
        if failing in ids:
            raise RuntimeError("boom")
        return [u.result(v=u["id"]) for u in batch]

    b.run(tool, over=b["items"].filter(f"id = {warm}"), batch=2)
    calls.clear()
    with pytest.raises(laceleaf.LaceleafError):
        b.run(tool, over=b.sql("SELECT * FROM items ORDER BY id"), into="out", batch=2, parallel=1, strict=True)
    assert calls == [[failing]]
    saved = [v for v, in b.sql("SELECT v FROM out").fetchall()] if "out" in b.names() else []
    assert saved == ([warm] if warm < failing else [])


def test_a_promoted_new_document_keeps_the_preview_bytes(b, tmp_path):
    """A preview row shows a made document by name, and saving it stores the bytes the preview made, even after the file
    it came from changes."""
    from conftest import make_pdf

    b.add_table("items", [{"id": 1}], key="id")
    src = make_pdf(tmp_path / "mutable.pdf", ["Original Preview Page"])
    original = src.read_bytes()
    calls = []

    @laceleaf.tool(columns={"artifact": laceleaf.Document})
    def make_doc(row):
        calls.append(row["id"])
        return {"artifact": row.new_document(src, name="out.pdf")}

    preview = b["items"].run(make_doc)
    assert preview.rows[0]["artifact"] == "out.pdf"
    make_pdf(src, ["MUTATED AFTER PREVIEW"])
    assert src.read_bytes() != original
    saved = b["items"].run(make_doc, into="made").summary
    assert (saved.reused_from_preview, saved.processed, calls) == (1, 0, [1])
    (blob,) = b.sql('SELECT blob FROM "made.artifact"').fetchone()
    assert (b.path / "blobs" / blob).read_bytes() == original


def test_an_upstream_edit_drops_only_that_unit_from_the_preview(b):
    """After one upstream row changes and its layer refreshes, a save reuses the preview for the other units and calls the
    tool for that unit alone."""
    b.add_table("notes", [{"id": 1, "txt": "a"}, {"id": 2, "txt": "b"}, {"id": 3, "txt": "c"}], key="id")

    @laceleaf.tool(columns={"upper": str})
    def prep(row):
        return {"upper": row["txt"].upper()}

    calls = []

    @laceleaf.tool(columns={"out": str})
    def wrap(row):
        calls.append(row["id"])
        return {"out": f"[{row.using['prepped'][0]['upper']}]"}

    b["notes"].run(prep, into="prepped")
    preview = b["notes"].run(wrap, using=["prepped"])
    assert sorted(calls) == [1, 2, 3]
    calls.clear()
    b.add_table("notes", [{"id": 2, "txt": "b_edited"}], key="id")
    b["notes"].run(prep, into="prepped")
    p = b["notes"].plan(wrap, using=["prepped"], into="wrapped")
    assert (p.reused, p.reused_from_preview, p.to_run) == (2, 2, 1)
    s = b["notes"].run(wrap, using=["prepped"], into="wrapped").summary
    assert (s.reused, s.reused_from_preview, s.processed, calls) == (2, 2, 1, [2])
    assert dict(b.sql("SELECT id, out FROM wrapped").fetchall()) == {1: "[A]", 2: "[B_EDITED]", 3: "[C]"}
    del preview


@pytest.mark.parametrize("kind", ["bytearray", "memoryview"])
def test_a_promoted_buffer_document_keeps_the_preview_bytes(b, tmp_path, kind):
    """Codex #8805: a new_document made from a writable buffer is frozen at preview time, so changing the buffer
    before the save does not change what is stored."""
    from conftest import make_pdf

    b.add_table("items", [{"id": 1}], key="id")
    original = make_pdf(tmp_path / "a.pdf", ["Original Preview Page"]).read_bytes()
    replacement = make_pdf(tmp_path / "b.pdf", ["Replaced Preview Page"]).read_bytes()
    assert len(original) == len(replacement) and original != replacement
    buf = bytearray(original)
    calls = []

    @laceleaf.tool(columns={"artifact": laceleaf.Document})
    def make_doc(row):
        calls.append(row["id"])
        data = buf if kind == "bytearray" else memoryview(buf)
        return {"artifact": row.new_document(data, name="out.pdf")}

    preview = b["items"].run(make_doc)
    buf[:] = replacement
    saved = b["items"].run(make_doc, into="made").summary
    assert (saved.reused_from_preview, saved.processed, calls) == (1, 0, [1])
    (blob,) = b.sql('SELECT blob FROM "made.artifact"').fetchone()
    assert (b.path / "blobs" / blob).read_bytes() == original
    del preview


@pytest.mark.parametrize("parallel", [1, 2])
def test_a_grouped_preview_that_cites_its_members_saves_without_a_call(b, parallel):
    """A selection tool's results may cite its group's member rows and their `using` rows. A group saved from a
    preview is not called, and its citations still check against its members."""
    b.add_table("items", pa.table({"id": [1, 2, 3, 4], "g": ["a", "a", "b", "b"],
                                    "label": ["one", "two", "three", "four"]}), key="id")

    @laceleaf.tool(columns={"norm": str})
    def norm(row):
        return {"norm": row["label"].upper(), "cite": row.cite(row["label"], field="label")}

    calls = []

    @laceleaf.tool(columns={"n": int}, input="selection")
    def combine(group):
        calls.append(group.group_key)
        cites = [r.cite(r["label"], field="label") for r in group] + [u["cite"] for u in group.using["normed"]]
        return {"n": len(group), "cite": cites}

    b.run(norm, over="items", into="normed")
    preview = b["items"].per("g").run(combine, using=["normed"])
    assert len(calls) == 2
    calls.clear()
    s = b["items"].per("g").run(combine, using=["normed"], into="groups", parallel=parallel).summary
    assert (s.failed, s.reused_from_preview, s.processed, calls) == (0, 2, 0, []), s.failures
    assert sorted(n for n, in b.sql("SELECT n FROM groups").fetchall()) == [2, 2]
    assert len(b.sql("SELECT * FROM groups_evidence").fetchall()) == 8
    del preview
