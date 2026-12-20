"""Ways to pass a tool its settings and inputs: keyword calls, callable columns, relations that become `using=` or
`reference=` inputs, and any sequence or Arrow stream."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from collections import UserList
from pathlib import Path
from typing import Any

import pytest
from conftest import make_pdf

import laceleaf


def test_dynamic_callable_columns_across_plan_unsaved_and_saved_run(b):
    b.add_table("docs", [{"id": 1, "text": "Case 42 filed 2026-01-15"}], key="id")

    @laceleaf.tool(columns=lambda settings: {name: str for name in settings["fields"]})
    def extract(row, *, fields):
        return {name: f"{name}:{row['text']}" for name in fields}

    p = b.plan(extract(fields=["case_num", "filed_at"]), over="docs", into="extracted")
    assert p.to_run == 1

    preview = b["docs"].run(extract(fields=["case_num", "filed_at"]))
    assert preview.columns == [("case_num", "str"), ("filed_at", "str")]
    assert len(preview) == 1 and preview[0]["case_num"] == "case_num:Case 42 filed 2026-01-15"

    s = b.run(extract(fields=["case_num", "filed_at"]), over="docs", into="extracted").summary
    assert s.reused == 1 and s.processed == 0
    assert set(b.sql("SELECT case_num, filed_at FROM extracted").columns) == {"case_num", "filed_at"}


def test_keyword_calls_configure_a_tool_and_unit_calls_run_it(b):
    """Keyword calls configure @laceleaf.tool, reuse identically, and an unknown setting is refused."""
    notes = b.add_table(
        "notes",
        [
            {"id": 1, "body": "alpha"},
            {"id": 2, "body": "beta"},
        ],
        key="id",
    )

    calls: list[tuple[int, str]] = []

    @laceleaf.tool(columns={"label": str})
    def tag(row, *, prefix: str = "raw", upper: bool = False):
        calls.append((row["id"], prefix))
        text = str(row["body"]).upper() if upper else str(row["body"])
        return {"label": f"{prefix}:{text}"}

    # Direct unit invocation (positional, first-arg keyword, or .fn) calls the function directly.
    assert tag({"id": 9, "body": "hi"}, prefix="d") == {"label": "d:hi"}
    assert tag(row={"id": 10, "body": "hi"}, prefix="k", upper=True) == {"label": "k:HI"}
    assert tag.fn({"id": 11, "body": "hi"}, prefix="f") == {"label": "f:hi"}
    assert calls == [(9, "d"), (10, "k"), (11, "f")]
    calls.clear()

    # Keyword-only call and zero-arg call return ConfiguredTool.
    assert isinstance(tag(prefix="v1", upper=True), laceleaf.ConfiguredTool)
    assert isinstance(tag(), laceleaf.ConfiguredTool)

    # Same keyword values reuse with 0 calls; changed values rerun the existing rows.
    s1 = notes.run(tag(prefix="v1", upper=True), into="tagged").summary
    assert s1.with_results == 2 and len(calls) == 2
    assert notes.plan(tag(prefix="v1", upper=True), into="tagged").reused == 2
    assert notes.run(tag(prefix="v1", upper=True), into="tagged").summary.reused == 2
    assert len(calls) == 2
    assert notes.plan(tag(prefix="v2", upper=True), into="tagged").rerun == {"settings changed": 2}
    assert notes.run(tag(prefix="v2", upper=True), into="tagged").summary.with_results == 2
    assert b.sql("SELECT label FROM tagged ORDER BY id").fetchall() == [("v2:ALPHA",), ("v2:BETA",)]

    # Zero-arg tool call matches uncalled tool function identically.
    calls.clear()
    assert notes.run(tag(), into="tagged_default").summary.with_results == 2
    assert notes.plan(tag, into="tagged_default").reused == 2
    assert notes.run(tag, into="tagged_default").summary.reused == 2
    assert len(calls) == 2

    # Unknown keyword argument raises LaceleafError("unknown_setting") cleanly.
    with pytest.raises(laceleaf.LaceleafError) as exc:
        notes.plan(tag(not_a_setting=1), into="bad")
    assert exc.value.code == "unknown_setting"


def test_names_may_come_in_any_sequence_and_over_in_any_arrow_stream(b):
    b.add_table("items", [{"id": 1, "txt": "alpha"}, {"id": 2, "txt": "beta"}], key=UserList(["id"]))
    b.add_table("lookup", [{"k": "alpha"}], key="k")

    @laceleaf.tool(columns={"v": str})
    def upper(row):
        return {"v": row["txt"].upper()}

    @laceleaf.tool(columns={"out": str})
    def joined(row):
        return {"out": f"{row.using['s1'][0]['v']}:{len(row.reference_rows('lookup'))}"}

    b.run(upper, over="items", into="s1")
    wiring = {"using": UserList(["s1"]), "reference": UserList(["lookup"])}
    assert b.plan(joined, over="items", into="s2", **wiring).to_run == 2
    b.run(joined, over="items", into="s2", **wiring)
    assert b.sql("SELECT out FROM s2 ORDER BY out").fetchall() == [("ALPHA:1",), ("BETA:1",)]

    class FrameLike:   # a DataFrame from a library laceleaf does not know
        def __arrow_c_stream__(self, requested_schema=None):
            return b.sql("SELECT unit_ref FROM items WHERE id = 2").arrow().__arrow_c_stream__(requested_schema)

    assert [r["v"] for r in b.run(upper, over=FrameLike(), reuse=False)] == ["BETA"]


def test_relation_handle_validation_and_automatic_dependency_tracking(
    b: laceleaf.Bucket, tmp_path: Path
) -> None:
    """Passing whole Relation kwargs wires using=/reference= automatically; cross-bucket and filtered/projected handles are refused."""
    make_pdf(tmp_path / "doc1.pdf", ["Hello world"])
    filings = b.add_files("filings", [tmp_path / "doc1.pdf"], root=tmp_path)
    pages = b.pages(filings)

    @laceleaf.tool(columns={"text": str})
    def read_page(page: laceleaf.Page) -> dict[str, str]:
        return {"text": page.text()}

    native_text = pages.run(read_page, into="native_text")
    ocr_text = pages.filter("false").run(read_page, into="ocr_text")

    # 1. reference_args=("primary", "fallback") wires passed Relation handles as reference= automatically
    @laceleaf.tool(columns={"page": int, "text": str}, reference_args=("primary", "fallback"))
    def fill_pages(file: laceleaf.File, *, primary: Any, fallback: Any) -> list[dict[str, Any]]:
        fb_rows = file.reference[fallback].project("page, text").fetchall()
        pr_rel = file.reference[primary]
        pr_rows = dict(pr_rel.project("page, text").fetchall()) if "page" in pr_rel.columns else {}
        return [{"key": f"p{p}", "page": int(p), "text": str(pr_rows.get(p, t))} for p, t in fb_rows]

    page_text = filings.run(fill_pages(primary=ocr_text, fallback=native_text), into="page_text")
    assert page_text.summary.with_results == 1 and page_text.summary.failed == 0

    # 2. Passing whole layer Relation (not in reference_args) wires using= automatically
    ext_calls: list[str] = []

    @laceleaf.tool(columns={"body": str})
    def extract_text(file: laceleaf.File, *, source: Any) -> dict[str, str]:
        ext_calls.append(file.file)
        rows = file.using[source]
        return {"body": " ".join(str(r["text"]) for r in rows)}

    extracted = filings.run(extract_text(source=page_text), into="extracted")
    assert extracted.summary.with_results == 1 and ext_calls == ["doc1.pdf"]

    # 3. Template-like object with __laceleaf_deps__() wires dependencies and validates handles
    class SimpleTemplate:
        def __init__(self, text: str, **layers: Any) -> None:
            self.text = text
            self.layers = layers

        def __laceleaf_deps__(self) -> dict[str, Any]:
            return self.layers

        def __laceleaf_fingerprint__(self) -> tuple[Any, ...]:
            return ("SimpleTemplate", self.text, tuple(sorted((k, getattr(v, "name", None)) for k, v in self.layers.items())))

    @laceleaf.tool(columns={"rendered": str})
    def render_tpl(file: laceleaf.File, *, source: SimpleTemplate) -> dict[str, str]:
        parts = [str(r["text"]) for r in file.using[source.layers["pages"]]]
        return {"rendered": f"{source.text}:{' '.join(parts)}"}

    tpl_out = filings.run(render_tpl(source=SimpleTemplate("T", pages=page_text)), into="tpl_out")
    assert tpl_out.summary.with_results == 1

    # 4. Cross-bucket Relation handle with same layer name is REFUSED before executing
    ext_calls.clear()
    with laceleaf.open(tmp_path / "other_bucket", create=True) as other_b:
        other_filings = other_b.add_files("filings", [tmp_path / "doc1.pdf"], root=tmp_path)
        other_native = other_b.pages(other_filings).run(read_page, into="page_text")
        with pytest.raises(laceleaf.LaceleafError) as exc_cross:
            filings.plan(extract_text(source=other_native), into="bad_cross")
        assert exc_cross.value.code == "invalid_argument" and ext_calls == []
        with pytest.raises(laceleaf.LaceleafError) as exc_cross_pages:
            b.pages(other_filings)
        assert exc_cross_pages.value.code == "invalid_argument"

    # 5. Filtered or projected Relation handles passed as tool inputs are REFUSED before executing
    with pytest.raises(laceleaf.LaceleafError) as exc_filt:
        filings.run(extract_text(source=page_text.filter("page = 1")), into="bad_filt")
    assert exc_filt.value.code == "invalid_argument" and ext_calls == []

    with pytest.raises(laceleaf.LaceleafError) as exc_proj:
        filings.run(extract_text(source=page_text.project("text")), into="bad_proj")
    assert exc_proj.value.code == "invalid_argument" and ext_calls == []

    with pytest.raises(laceleaf.LaceleafError) as exc_tpl_filt:
        filings.run(render_tpl(source=SimpleTemplate("T", pages=page_text.filter("page = 1"))), into="bad_tpl")
    assert exc_tpl_filt.value.code == "invalid_argument"


@pytest.mark.slow
def test_typed_tool_caller_mypy_strict(tmp_path):
    """mypy --strict accepts keyword-config, positional-unit, and named-unit calls, and rejects positional-only config."""
    sample = tmp_path / "typed_caller.py"
    sample.write_text(
        "from __future__ import annotations\n"
        "import laceleaf\n\n"
        "@laceleaf.tool(columns={'tag': str})\n"
        "def label(row: laceleaf.Row, *, prefix: str) -> dict[str, str]:\n"
        "    return {'tag': f'{prefix}:{row[\"id\"]}'}\n\n"
        "@laceleaf.tool(columns={'tag': str})\n"
        "def label_pos(row: laceleaf.Row, prefix: str) -> dict[str, str]:\n"
        "    return {'tag': f'{prefix}:{row[\"id\"]}'}\n\n"
        "@laceleaf.tool(columns={'ok': bool})\n"
        "def mark(row: laceleaf.Row) -> dict[str, bool]:\n"
        "    return {'ok': True}\n\n"
        "def run_typed(bucket: laceleaf.Bucket, row: laceleaf.Row) -> dict[str, str]:\n"
        "    cfg: laceleaf.ConfiguredTool = label(prefix='P')\n"
        "    cfg_pos: laceleaf.ConfiguredTool = label_pos(prefix='P')\n"
        "    saved_rel: laceleaf.Relation = bucket.run(cfg, over='payments', into='labels')\n"
        "    bucket.run(cfg_pos, over='payments', into='labels_pos')\n"
        "    bucket.run(label(prefix='P'), over='payments', into='labels')\n"
        "    saved_rel2: laceleaf.Relation = bucket['payments'].run(label(prefix='P'), into='labels')\n"
        "    preview_res: laceleaf.Preview = bucket['payments'].run(label(prefix='P'))\n"
        "    bucket['payments'].run(mark(), into='marks')\n"
        "    bucket['payments'].run(mark, into='marks')\n"
        "    direct_mark: dict[str, bool] = mark(row)\n"
        "    direct_mark_kw: dict[str, bool] = mark(row=row)\n"
        "    direct_label: dict[str, str] = label(row, prefix='P')\n"
        "    direct_label_kw: dict[str, str] = label(row=row, prefix='P')\n"
        "    direct_fn: dict[str, str] = label.fn(row, prefix='P')\n"
        "    direct_pos: dict[str, str] = label_pos(row, 'P')\n"
        "    direct_pos_kw: dict[str, str] = label_pos(row=row, prefix='P')\n"
        "    _ = (saved_rel, saved_rel2, preview_res, direct_mark, direct_mark_kw, direct_label, direct_fn, direct_pos, direct_pos_kw)\n"
        "    return direct_label_kw\n",
        encoding="utf-8",
    )
    bad_sample = tmp_path / "typed_caller_bad_positional.py"
    bad_sample.write_text(
        "from __future__ import annotations\n"
        "import laceleaf\n\n"
        "@laceleaf.tool(columns={'tag': str})\n"
        "def label_pos(row: laceleaf.Row, prefix: str) -> dict[str, str]:\n"
        "    return {'tag': f'{prefix}:{row[\"id\"]}'}\n\n"
        "def bad() -> laceleaf.ConfiguredTool:\n"
        "    return label_pos('P')\n",
        encoding="utf-8",
    )
    mypy_cmd = (
        [shutil.which("uvx") or "uvx", "mypy"]
        if shutil.which("uvx")
        else [sys.executable, "-m", "mypy"]
    )
    cache_dir = str(tmp_path / ".mypy_cache")
    env = {**os.environ, "MYPYPATH": str(Path(__file__).resolve().parents[1] / "src")}
    proc = subprocess.run(
        [*mypy_cmd, "--strict", "--cache-dir", cache_dir, "--python-executable", sys.executable, str(sample)],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, f"mypy --strict failed:\n{proc.stdout}\n{proc.stderr}"

    bad_proc = subprocess.run(
        [*mypy_cmd, "--strict", "--cache-dir", cache_dir, "--python-executable", sys.executable, str(bad_sample)],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert bad_proc.returncode != 0, "expected mypy --strict to reject label_pos('P')"
    assert "call-overload" in bad_proc.stdout


def test_input_handle_preserves_saved_collection_fingerprint():
    from laceleaf.core.spec import fingerprint

    assert fingerprint(laceleaf.InputHandle("docs", "collection")) == [
        "laceleaf.tools.RelationRef",
        ["tuple", [["str", "'RelationRef'"], ["str", "'files'"], ["str", "'docs'"]]],
    ]
