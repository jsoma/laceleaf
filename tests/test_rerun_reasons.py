"""What makes a saved unit run again (its tool, settings, source row, `using=` or `reference=` inputs, or an upstream
recipe), the reason plans and summaries print for it, and what is reused."""
from __future__ import annotations

import importlib.util
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pr3_fakes as fakes
import pyarrow as pa
import pytest
from conftest import make_pdf
from pr3_fakes import counts

import laceleaf
from laceleaf.pipeline import run as runs

CALLS: Counter = Counter()


_FP_TOOL = '''
import re
import laceleaf
from fp_other_mod import outside

PATTERN = re.compile(r"CTR-\\d+")
UNUSED = "v1"
ALIASES = {"CTR-22": ["ctr-22", ("x", 1)], "tags": {"a", "b"}}
SUFFIX = ""


def deepest(text):
    return text.upper() + SUFFIX


def helper(text):
    return deepest(text)


@laceleaf.tool(columns={"ref": str})
def refs(row):
    return [{"ref": outside(helper(m[0]))} for m in PATTERN.finditer(row["memo"]) if m[0] in ALIASES or True]
'''


_FP_OTHER = '''
def outside(text):
    return text
'''


def _load_fp_tool(folder: Path, tool: str = _FP_TOOL, other: str = _FP_OTHER) -> Any:
    folder.mkdir(exist_ok=True)
    modules: dict[str, Any] = {}
    for name, source in (("fp_other_mod", other), ("fp_story_mod", tool)):
        path = folder / f"{name}.py"
        path.write_text(source, encoding="utf-8")
        spec = importlib.util.spec_from_file_location(name, path)
        assert spec is not None
        mod = importlib.util.module_from_spec(spec)
        modules[name] = sys.modules[name] = mod
        exec(compile(source, str(path), "exec"), mod.__dict__)
    return modules["fp_story_mod"].refs


def test_tool_fingerprint_names_changed_parts_and_ignores_unrelated_edits(
    b: laceleaf.Bucket, tmp_path: Path
) -> None:
    def changed(summary_or_plan: Any) -> list[str]:
        return [n for n in summary_or_plan.notices if "has changed" in n]

    try:
        b.add_table("payments", pa.table({"id": [1, 2], "memo": ["CTR-1 and ctr-9", "CTR-22"]}), key="id")
        assert b.run(_load_fp_tool(tmp_path / "code"), over="payments", into="refs").summary.processed == 2

        # Unrelated changes (unused constant, reordered set/dict, outside module) reuse cleanly.
        for tool_src, other_src in [
            (_FP_TOOL.replace('UNUSED = "v1"', 'UNUSED = "v2"'), _FP_OTHER),
            (
                _FP_TOOL.replace(
                    '{"CTR-22": ["ctr-22", ("x", 1)], "tags": {"a", "b"}}',
                    '{"tags": {"b", "a"}, "CTR-22": ["ctr-22", ("x", 1)]}',
                ),
                _FP_OTHER,
            ),
            (_FP_TOOL, _FP_OTHER.replace("return text", "return text + '?'")),
        ]:
            s = b.run(_load_fp_tool(tmp_path / "code", tool=tool_src, other=other_src), over="payments", into="refs").summary
            assert (s.processed, s.reused) == (0, 2) and not changed(s)

        # Individual edits rerun and name the exact changed part in both plan() and run().
        for edited, expected in [
            (_FP_TOOL.replace('re.compile(r"CTR-\\d+")', 're.compile(r"CTR-\\d+", re.I)'), "(PATTERN)"),
            (_FP_TOOL.replace('("x", 1)', '("x", 2)'), "(ALIASES)"),
            (_FP_TOOL.replace("return deepest(text)", 'return deepest(text) + "!"'), "(helper)"),
            (_FP_TOOL.replace("return text.upper() + SUFFIX", "return text.lower() + SUFFIX"), "(deepest)"),
            (_FP_TOOL.replace('SUFFIX = ""', 'SUFFIX = "!"'), "(SUFFIX)"),
            (_FP_TOOL.replace("if m[0] in ALIASES or True", "if m[0] in ALIASES or 1 == 1"), "(tool body)"),
        ]:
            b.run(_load_fp_tool(tmp_path / "code"), over="payments", into="refs")
            fn = _load_fp_tool(tmp_path / "code", tool=edited)
            p = b.plan(fn, over="payments", into="refs")
            s = b.run(fn, over="payments", into="refs").summary
            assert (p.to_run, s.processed) == (2, 2) and changed(s) == changed(p)
            assert "2 rerun (tool changed)" in str(s)
            assert len(changed(s)) == 1 and expected in changed(s)[0]

        fixed = _FP_TOOL.replace('re.compile(r"CTR-\\d+")', 're.compile(r"CTR-\\d+", re.I)')
        redo = b.run(_load_fp_tool(tmp_path / "code", tool=fixed), over="payments", into="refs").summary
        assert redo.processed == 2
        assert sorted(r for (r,) in b.sql("SELECT ref FROM refs").fetchall()) == ["CTR-1", "CTR-22", "CTR-9"]
    finally:
        sys.modules.pop("fp_other_mod", None)
        sys.modules.pop("fp_story_mod", None)


def test_changed_tool_settings_or_reference_names_rerun_only_the_rows_selected(b: laceleaf.Bucket) -> None:
    b.add_table("items", pa.table({"id": [1, 2], "txt": ["alpha", "beta"]}), key="id")
    b.add_table("ref_a", pa.table({"k": [1], "v": ["A"]}), key="k")
    b.add_table("ref_b", pa.table({"k": [1], "v": ["B"]}), key="k")
    calls: list[tuple[str, int]] = []

    @laceleaf.tool(columns={"out": str})
    def tag(row: laceleaf.Row, *, model: str = "flash", instruction: str = "v1") -> dict[str, str]:
        calls.append((f"{model}:{instruction}", int(row["id"])))
        return {"out": f"{model}:{instruction}:{row['txt']}"}

    @laceleaf.tool(columns={"out": str})
    def alt_tag(row: laceleaf.Row) -> dict[str, str]:
        calls.append(("alt", int(row["id"])))
        return {"out": f"alt:{row['txt']}"}

    s1 = b["items"].run(tag(model="flash", instruction="v1"), into="tagged").summary
    assert s1.processed == 2 and len(calls) == 2

    # 1. Edited instruction: the free plan counts the reruns first, then the run replaces both rows
    calls.clear()
    edited = tag(model="flash", instruction="v2")
    p_changed = b["items"].plan(edited, into="tagged")
    assert (p_changed.to_run, p_changed.rerun) == (2, {"settings changed": 2}) and calls == []
    s_changed = b["items"].run(edited, into="tagged").summary
    assert s_changed.processed == 2 and "2 rerun (settings changed)" in str(s_changed)
    assert dict(b.sql("SELECT id, out FROM tagged").fetchall()) == {1: "flash:v2:alpha", 2: "flash:v2:beta"}

    # 2. A different tool into the layer replaces the rows it is run over and leaves the others
    calls.clear()
    s_tool = b["items"].filter("id = 1").run(alt_tag, into="tagged").summary
    assert (s_tool.processed, s_tool.rerun) == (1, {"tool changed": 1}) and calls == [("alt", 1)]
    assert sorted(b.sql("SELECT made_by FROM tagged_status").fetchall()) == [("alt_tag",), ("tag",)]
    assert dict(b.sql("SELECT id, out FROM tagged").fetchall()) == {1: "alt:alpha", 2: "flash:v2:beta"}

    # 3. Mixed selection (1 row of another recipe + 1 brand-new row): both run, one of them a rerun
    b.add_table("items", pa.table({"id": [4], "txt": ["delta"]}), key="id")
    calls.clear()
    mixed = b["items"].filter("id IN (2, 4)")
    p_mix = mixed.plan(tag(model="pro", instruction="v3"), into="tagged")
    assert (p_mix.to_run, p_mix.rerun) == (2, {"settings changed": 1})
    assert mixed.plan(edited, into="tagged").to_run == 1   # edited still matches id=2
    mixed.run(tag(model="pro", instruction="v3"), into="tagged")
    assert sorted(calls) == [("pro:v3", 2), ("pro:v3", 4)]

    # 4. Changing reference= layer names on existing rows reruns them
    b["items"].filter("id = 1").run(tag(model="flash", instruction="v1"), into="ref_layer", reference=["ref_a"])
    calls.clear()
    s_ref = b["items"].filter("id = 1").run(
        tag(model="flash", instruction="v1"), into="ref_layer", reference=["ref_b"]).summary
    assert s_ref.rerun == {"settings changed": 1} and calls == [("flash:v1", 1)]


def test_a_setting_object_is_told_apart_by_its_own_fingerprint(b):
    b.add_table("filings", [{"id": "digital", "txt": "dig1"}], key="id")

    class Template:
        def __init__(self, text: str) -> None:
            self.text = text

        def __laceleaf_fingerprint__(self) -> tuple[str, str]:
            return ("Template", self.text)

    @laceleaf.tool(columns={"out": str})
    def render(row, *, source):
        return {"out": f"{type(source).__name__}:{row['txt']}"}

    b["filings"].run(render(source="txt"), into="rendered")
    assert b["filings"].plan(render(source="txt"), into="rendered").reused == 1
    assert b["filings"].plan(render(source=Template("txt")), into="rendered").rerun == {
        "settings changed": 1}


@pytest.fixture
def t1(b):
    CALLS.clear()
    b.add_table("t1", pa.table({"id": [0, 1, 2], "x": [0, 1, 2]}), key="id")
    return b


@laceleaf.tool(columns={"v": int})
def per(row):
    CALLS["per"] += 1
    return {"v": row["x"]} if row["x"] > 0 else []


def test_an_edited_row_prints_as_input_changed(t1):
    b = t1
    b["t1"].run(per, into="pu")
    b.add_table("t1", pa.table({"id": [0, 1, 2], "x": [0, 1, 20]}), key="id")
    assert counts(b["t1"].plan(per, into="pu")) == "3 rows from t1 -> pu: 1 to run, 1 rerun (input changed), 2 reused"
    s = b["t1"].run(per, into="pu").summary
    assert counts(s) == ("pu: 1 processed (1 with results, 0 nothing found, 0 failed), 1 rerun (input changed), "
                      "2 reused, 0 waiting")


@laceleaf.tool(columns={"m": int})
def match(row):
    return {"m": len(row.reference["ref"])}


def test_a_changed_reference_table_reruns_every_unit(t1):
    b = t1
    b.add_table("ref", pa.table({"k": [1]}), key="k")
    b["t1"].run(match, reference="ref", into="mm")
    b.add_table("ref", pa.table({"k": [1, 2]}), key="k")
    assert b.sql("SELECT DISTINCT state FROM mm_status").fetchall() == [("out_of_date",)]
    assert counts(b["t1"].plan(match, reference="ref", into="mm")) == (
        "3 rows from t1 -> mm: 3 to run, 3 rerun (reference changed)")
    s = b["t1"].run(match, reference="ref", into="mm").summary
    assert counts(s) == ("mm: 3 processed (3 with results, 0 nothing found, 0 failed), 3 rerun (reference changed), "
                      "0 reused, 0 waiting")


def test_reference_data_update_auto_refreshes(b: laceleaf.Bucket, tmp_path: Path) -> None:
    """New rows in a reference= layer rerun its readers; a reader whose output did not change is reused downstream."""
    make_pdf(tmp_path / "born.pdf", ["Case 101", "Filed 2025-01-02"])
    make_pdf(tmp_path / "scan.pdf", ["", ""])
    b.add_files("filings", sorted(tmp_path.glob("*.pdf")), root=tmp_path)

    @laceleaf.tool(columns={"text": str, "chars": int})
    def native_reader(page: laceleaf.Page) -> dict[str, object]:
        txt = page.text().strip()
        return {"text": txt, "chars": len(txt)}

    @laceleaf.tool(columns={"text": str, "chars": int})
    def ocr_reader(page: laceleaf.Page, *, tag: str = "v1") -> dict[str, object]:
        txt = f"OCR {tag} p{page.number}"
        return {"text": txt, "chars": len(txt)}

    fill_calls: list[str] = []

    @laceleaf.tool(columns={"page": int, "text": str})
    def fill_pages(file: laceleaf.File) -> list[dict[str, object]]:
        fill_calls.append(file.file)
        native_rows = {
            int(p): str(t)
            for p, t in file.reference["native_text"]
            .filter(f"file = '{file.file}'")
            .project("page, text")
            .fetchall()
        }
        ocr_rel = file.reference["ocr_text"]
        ocr_rows = (
            {
                int(p): str(t)
                for p, t in ocr_rel.filter(f"file = '{file.file}'").project("page, text").fetchall()
            }
            if "file" in ocr_rel.columns and "page" in ocr_rel.columns
            else {}
        )
        out: list[dict[str, object]] = []
        for p in sorted(native_rows.keys() | ocr_rows.keys()):
            out.append({"key": f"p{p}", "page": p, "text": ocr_rows.get(p, native_rows.get(p, ""))})
        return out

    extract_calls: list[str] = []

    @laceleaf.tool(columns={"joined": str})
    def extract_filing(file: laceleaf.File) -> dict[str, str]:
        extract_calls.append(file.file)
        pages = sorted(file.using["page_text"], key=lambda r: int(r["page"]))
        return {"joined": " | ".join(str(r["text"]) for r in pages)}

    # Step 1: native_text on all pages; empty ocr_text layer (0 blank pages processed yet)
    s_native = b.pages("filings").run(native_reader, into="native_text").summary
    assert s_native.with_results == 4 and s_native.failed == 0
    s_ocr_empty = b.pages("filings").filter("false").run(ocr_reader, into="ocr_text").summary
    assert s_ocr_empty.processed == 0 and s_ocr_empty.failed == 0

    # Step 2: fill_pages runs on both filings; downstream extract_filing runs on both
    s_fill_1 = b["filings"].run(fill_pages, into="page_text", reference=["ocr_text", "native_text"]).summary
    assert s_fill_1.with_results == 2 and s_fill_1.failed == 0 and sorted(fill_calls) == ["born.pdf", "scan.pdf"]
    s_ext_1 = b["filings"].run(extract_filing, into="extracted", using=["page_text"]).summary
    assert s_ext_1.with_results == 2 and s_ext_1.failed == 0 and sorted(extract_calls) == ["born.pdf", "scan.pdf"]

    # Step 3: OCR runs on scan.pdf's 2 blank pages -> reference= layer ocr_text changed
    fill_calls.clear()
    extract_calls.clear()
    blank_pages = b.pages("filings").filter(
        "(file, page) IN (SELECT file, page FROM native_text WHERE chars = 0)"
    )
    s_ocr = blank_pages.run(ocr_reader(tag="v1"), into="ocr_text").summary
    assert s_ocr.with_results == 2 and s_ocr.failed == 0

    p_fill = b["filings"].plan(fill_pages, into="page_text", reference=["ocr_text", "native_text"])
    assert p_fill.to_run == 2 and p_fill.rerun == {"reference changed": 2}
    s_fill_2 = b["filings"].run(fill_pages, into="page_text", reference=["ocr_text", "native_text"]).summary
    assert s_fill_2.with_results == 2 and s_fill_2.failed == 0 and sorted(fill_calls) == ["born.pdf", "scan.pdf"]

    # Downstream extract_filing refreshes ONLY scan.pdf because born.pdf's results_sig did not change
    s_ext_2 = b["filings"].run(extract_filing, into="extracted", using=["page_text"]).summary
    assert s_ext_2.rerun == {"using= input changed": 1}
    assert s_ext_2.with_results == 1 and s_ext_2.failed == 0 and s_ext_2.reused == 1 and extract_calls == ["scan.pdf"]
    got = dict(b.sql("SELECT file, joined FROM extracted").fetchall())
    assert got == {
        "born.pdf": "Case 101 | Filed 2025-01-02",
        "scan.pdf": "OCR v1 p1 | OCR v1 p2",
    }

    # Step 4: a reopened bucket reuses with 0 tool calls
    fill_calls.clear()
    extract_calls.clear()
    with laceleaf.open(b.path) as reopened:
        s_fill_3 = reopened["filings"].run(fill_pages, into="page_text", reference=["ocr_text", "native_text"]).summary
        s_ext_3 = reopened["filings"].run(extract_filing, into="extracted", using=["page_text"]).summary
        assert (s_fill_3.processed, s_fill_3.reused) == (0, 2)
        assert (s_ext_3.processed, s_ext_3.reused) == (0, 2)
        assert fill_calls == [] and extract_calls == []


def test_a_waiting_unit_keeps_the_other_tools_result_and_is_not_counted_as_a_rerun(b):
    """Waiting units still wait when another tool's results are replaced, and are not counted as reruns."""
    b.add_table(
        "filings",
        [
            {"id": "ready_scan", "txt": "scan1"},
            {"id": "waiting_scan", "txt": "scan2"},
            {"id": "digital", "txt": "dig1"},
        ],
        key="id",
    )

    @laceleaf.tool(columns={"prep": str})
    def upstream(row):
        if row["id"] == "waiting_scan":
            raise RuntimeError("upstream failed")
        return {"prep": row["txt"]}

    @laceleaf.tool(columns={"body": str})
    def pdf_text(row):
        return {"body": f"native:{row['txt']}"}

    @laceleaf.tool(columns={"body": str})
    def ocr(row):
        return {"body": f"ocr:{row['txt']}"}

    b["filings"].run(upstream, into="prep_layer")
    b["filings"].run(pdf_text, into="page_text")

    scans = b.sql("SELECT unit_ref FROM filings WHERE id IN ('ready_scan', 'waiting_scan')")
    p = scans.plan(ocr, into="page_text", using=["prep_layer"])
    assert (p.to_run, p.rerun, p.waiting) == (1, {"tool changed": 1}, 1)
    assert "1 rerun (tool changed)" in str(p)

    s = scans.run(ocr, into="page_text", using=["prep_layer"]).summary
    assert s.processed == 1 and s.with_results == 1 and s.waiting == 1
    rows = dict(b.sql("SELECT id, body FROM page_text").fetchall())
    assert rows == {
        "ready_scan": "ocr:scan1",
        "waiting_scan": "native:scan2",
        "digital": "native:dig1",
    }


def test_a_failed_rerun_keeps_the_units_earlier_result(b):
    b.add_table("items", pa.table({"id": [1, 2], "txt": ["alpha", "beta"]}), key="id")

    @laceleaf.tool(columns={"word": str})
    def extract(row, fail_on=None):
        if row["id"] == fail_on:
            raise ValueError("boom")
        return {"word": row["txt"].upper()}

    b.run(extract, over="items", into="words")
    failed = b.run(extract(fail_on=1), over="items", into="words").summary
    assert (failed.failed, failed.with_results) == (1, 1)
    assert b.sql("SELECT word FROM words ORDER BY word").fetchall() == [("ALPHA",), ("BETA",)]
    assert b.sql("SELECT state, last_attempt, code FROM words_status WHERE last_attempt = 'failed'").fetchall() == [
        ("out_of_date", "failed", "tool_error")]


def test_units_a_stop_skipped_are_first_runs_and_the_finished_ones_rerun_on_a_code_edit(b):
    b.add_table("items", pa.table({"id": list(range(1, 8))}), key="id")
    seen = []

    @laceleaf.tool(name="numbers", columns={"v": int})
    def stops_after_two(row):
        if len(seen) == 2:
            raise laceleaf.Stop("budget cap")
        seen.append(row["id"])
        return {"v": row["id"]}

    @laceleaf.tool(name="numbers", columns={"v": int})
    def finishes(row):
        return {"v": row["id"]}

    stopped = b.run(stops_after_two, over="items", into="out").summary
    assert stopped.processed == 2 and any("budget cap" in n for n in stopped.notices)
    rest = b.run(finishes, over="items", into="out").summary
    assert (rest.processed, rest.rerun) == (7, {"tool changed": 2})
    assert b.sql("SELECT count(*) FROM out").fetchone() == (7,)


@laceleaf.tool(columns={"total": int}, input="selection")
def whole(sel):
    return [{"total": len(list(sel))}]


def test_a_recipe_using_a_selection_layer_is_refused(t1):
    b = t1
    b["t1"].run(whole, into="agg")   # recipes run per-unit tools only, so the selection layer comes from run()
    b.define("out", per, over="t1", using="agg")
    with pytest.raises(laceleaf.LaceleafError, match=r"reference='agg'") as e:
        b.plan()
    assert e.value.code == "invalid_argument"
    with pytest.raises(laceleaf.LaceleafError, match=r"reference='agg'") as e:
        b.refresh()
    assert e.value.code == "invalid_argument" and CALLS["per"] == 0


@laceleaf.tool(columns={"w": int})
def down(row):
    CALLS["down"] += 1
    (rows,) = row.using.values()   # `up` as run() names it, or as a recipe declares it
    return {"w": rows[0]["u"]}


def make_up(k):
    @laceleaf.tool(columns={"u": int}, name="up", version=k)
    def up_v(row):
        return {"u": row["x"] * k}
    return up_v


@pytest.fixture
def chain(b, monkeypatch):
    CALLS.clear()
    b.add_table("t1", pa.table({"id": [1, 2, 3], "x": [1, 2, 3]}), key="id")
    b.define("up", make_up(1), over="t1")
    b.define("down", down, over="t1", using="up")
    b.refresh()
    summaries: dict[str, str] = {}
    real = runs.run

    def spy(*a, **k):
        s = real(*a, **k)
        name, _, rest = counts(s).partition(": ")
        summaries[name.rpartition("_")[0]] = rest
        return s

    monkeypatch.setattr(runs, "run", spy)
    CALLS.clear()
    return b, summaries


def ws(b):
    return sorted(w for w, in b.sql("SELECT w FROM down").fetchall())


def test_a_redefined_upstream_reruns_down_with_inputs_changed(chain):
    b, summaries = chain
    b.define("up", make_up(2), over="t1")
    b.refresh()
    assert "3 rerun (tool changed)" in summaries["up"]
    assert summaries["down"] == ("3 processed (3 with results, 0 nothing found, 0 failed), 3 rerun (using= input changed), "
                                 "0 reused, 0 waiting")
    assert ws(b) == [2, 4, 6] and CALLS["down"] == 3


def make_sparse_up(version):
    @laceleaf.tool(columns={"u": int}, name="up", version=version)
    def sparse_up(row):
        return [] if row["x"] == 2 else {"u": row["x"]}
    return sparse_up


@laceleaf.tool(columns={"w": int})
def sparse_down(row):
    (rows,) = row.using.values()
    return {"w": rows[0]["u"] if rows else -1}


def test_a_redefined_upstream_that_again_found_nothing_still_reads_inputs_changed(b, monkeypatch):
    """An upstream unit that found nothing gives the same `using_sig` from any layer; the stage's new layer
    still says why that unit reruns."""
    b.add_table("t1", pa.table({"id": [1, 2, 3], "x": [1, 2, 3]}), key="id")
    b.define("up", make_sparse_up(1), over="t1")
    b.define("down", sparse_down, over="t1", using="up")
    b.refresh()
    seen: list[str] = []
    real = runs.run
    monkeypatch.setattr(runs, "run", lambda *a, **k: seen.append(str(s := real(*a, **k))) or s)
    b.define("up", make_sparse_up(2), over="t1")
    b.refresh()
    assert seen[-1].partition(": ")[2] == (
        "3 processed (3 with results, 0 nothing found, 0 failed), 3 rerun (using= input changed), 0 reused, 0 waiting")
    assert sorted(w for w, in b.sql("SELECT w FROM down").fetchall()) == [-1, 1, 3]


def test_an_upstream_with_new_values_under_the_same_name_still_invalidates_down(chain):
    b, summaries = chain
    # the same upstream recipe over changed data: same layers, new results
    b.add_table("t1", pa.table({"id": [1, 2, 3], "x": [1, 2, 30]}), key="id")
    b.refresh()
    assert ws(b) == [1, 2, 30] and CALLS["down"] == 1
    assert "1 rerun (input changed)" in summaries["down"]
    # a redefined upstream with other values, and then the first definition back: down follows each time
    b.define("up", make_up(5), over="t1")
    b.refresh()
    assert ws(b) == [5, 10, 150]
    b.define("up", make_up(1), over="t1")
    b.refresh()
    assert ws(b) == [1, 2, 30]
    assert b.plan().get("down").to_run == 0


def test_a_pinned_layer_is_retired_once_the_child_drops_it(b, tmp_path):
    for name in ("a", "b"):
        make_pdf(tmp_path / f"{name}.pdf", 2)
    b.add_files("files", [tmp_path / "a.pdf", tmp_path / "b.pdf"])
    b.format_views()
    desk = b.project("desk")
    kid = desk.project("kid")
    desk.define("ocr", fakes.ocr(engine="v1"), over=b.pages("pdfs"))
    kid.define("names", fakes.extract(model="m", label="n"), over=b.pages("pdfs"), using="ocr")
    b.refresh()
    old = desk.default("ocr")
    desk.define("ocr", fakes.ocr(engine="v2"), over=b.pages("pdfs"))
    b.refresh()
    assert desk.default("ocr") != old and kid.default("ocr") == old   # the kid still pins the old ocr
    assert b.sql(f'SELECT count(*) FROM "{old}"').fetchone() == (4,)
    b.drop("desk.kid.names")
    b.drop("desk.kid.ocr")   # the kid's pin of the old ocr
    b.refresh()
    assert kid.default("ocr") == desk.default("ocr")
    with pytest.raises(laceleaf.LaceleafError) as exc:
        b.sql(f'SELECT count(*) FROM "{old}"').fetchall()
    assert exc.value.code == "invalid_sql"
