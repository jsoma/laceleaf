"""Tests for Lane 3 AX error ergonomics, top-level lazy exports, offline scopes, render_surface, and CLI upgrades."""
from __future__ import annotations

import inspect
import json
import os
import subprocess
import sys
import warnings
from pathlib import Path
from typing import Any

import pytest
from conftest import make_pdf
from PIL import Image

import laceleaf
from laceleaf import cli
from laceleaf import offline as offline_mod
from laceleaf.core.registry import EngineRef, EngineRegistry
from laceleaf.errors import LaceleafError
from laceleaf.relation import _scrub_duckdb_error
from laceleaf.search import embedders
from laceleaf.sources import files as file_sources


def _run_cli(capsys: pytest.CaptureFixture[str], argv: list[str]) -> tuple[int, str, str]:
    code = cli.main(argv)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


# ---------------------------------------------------------------------------
# 1. Top-level lazy exports
# ---------------------------------------------------------------------------


def test_top_level_lazy_exports_ui_and_offline() -> None:
    assert "ui" in laceleaf.__all__ and "offline" in laceleaf.__all__
    assert "ui" in dir(laceleaf) and "offline" in dir(laceleaf)
    assert laceleaf.offline is offline_mod
    assert hasattr(laceleaf.ui, "copy_assets")

    # Verify `import laceleaf` does not eagerly import `laceleaf.ui` in a fresh interpreter.
    repo_src = str(Path(__file__).resolve().parents[1] / "src")
    env = {**os.environ, "PYTHONPATH": repo_src}
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, laceleaf; "
                "assert 'laceleaf.ui' not in sys.modules; "
                "assert hasattr(laceleaf.offline, 'offline_scope'); "
                "assert hasattr(laceleaf.ui, 'copy_assets'); "
                "assert 'laceleaf.ui' in sys.modules"
            ),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


# ---------------------------------------------------------------------------
# 2. Relation AX errors, DuckDB wrapping, scrubbing, per(), docstrings
# ---------------------------------------------------------------------------


def test_relation_getattr_alias_and_columns_hints(b: laceleaf.Bucket) -> None:
    b.add_table("items", [{"id": 1, "vendor": "Acme", "amount": 42.0}], key="id")
    rel = b["items"]

    for alias, expected_method in (
        ("where", ".filter()"),
        ("sort_values", ".order()"),
        ("order_by", ".order()"),
        ("to_pandas", ".df()"),
        ("to_dict", ".rows() or to_records()"),
        ("to_list", ".rows() or to_records()"),
        ("to_polars", ".pl()"),
        ("take", ".limit()"),
        ("top", ".limit()"),
    ):
        with pytest.raises(AttributeError) as exc:
            getattr(rel, alias)
        msg = str(exc.value)
        assert expected_method in msg
        assert "vendor" in msg and "amount" in msg

    with pytest.raises(AttributeError) as exc_unknown:
        _ = rel.no_such_col
    assert "no_such_col" in str(exc_unknown.value)
    assert "vendor" in str(exc_unknown.value) and "amount" in str(exc_unknown.value)


def test_relation_duckdb_errors_wrapped_and_scrubbed(tmp_path: Path, b: laceleaf.Bucket) -> None:
    b.add_table("items", [{"id": 1, "name": "a"}], key="id")
    b.add_table("other", [{"id": 1, "a": 1, "b": 2}], key="id")
    rel = b["items"]

    with pytest.raises(LaceleafError) as exc_filter:
        rel.filter("missing_col = 1")
    assert exc_filter.value.code == "invalid_sql"

    with pytest.raises(LaceleafError) as exc_filter_p:
        rel.filter("missing_col = ?", params=[1])
    assert exc_filter_p.value.code == "invalid_sql"
    assert "_laceleaf_filter_src" not in str(exc_filter_p.value)

    with pytest.raises(LaceleafError) as exc_order:
        rel.order("missing_col")
    assert exc_order.value.code == "invalid_sql"

    with pytest.raises(LaceleafError) as exc_proj:
        rel.project("missing_col")
    assert exc_proj.value.code == "invalid_sql"

    with pytest.raises(LaceleafError) as exc_join:
        rel.join(b["other"], "missing_col = id")
    assert exc_join.value.code == "invalid_sql"

    with pytest.raises(LaceleafError) as exc_union:
        rel.union(b["other"])
    assert exc_union.value.code == "invalid_sql"

    with pytest.raises(LaceleafError) as exc_inter:
        rel.intersect(b["other"])
    assert exc_inter.value.code == "invalid_sql"

    with pytest.raises(LaceleafError) as exc_exc:
        rel.except_(b["other"])
    assert exc_exc.value.code == "invalid_sql"

    with pytest.raises(LaceleafError) as exc_agg:
        rel.aggregate("sum(missing_col)")
    assert exc_agg.value.code == "invalid_sql"

    with pytest.raises(LaceleafError) as exc_gb:
        rel.groupby("id").agg("sum(missing_col)")
    assert exc_gb.value.code == "invalid_sql"

    with pytest.raises(LaceleafError) as exc_rec:
        b.sql("SELECT 1 // 0").to_records()
    assert exc_rec.value.code == "invalid_sql"

    # Scrubbing helper removes internal DuckDB names cleanly.
    scrubbed = _scrub_duckdb_error("Binder Error in _laceleaf_filter_src joining _files__docs and _probe__docs")
    assert "_laceleaf_filter_src" not in scrubbed
    assert "_files__" not in scrubbed
    assert "_probe__" not in scrubbed
    assert "<relation>" in scrubbed and "docs" in scrubbed


def test_relation_per_lists_available_columns(b: laceleaf.Bucket) -> None:
    b.add_table("items", [{"id": 1, "vendor": "Acme"}], key="id")
    with pytest.raises(LaceleafError) as exc:
        b["items"].per("missing_col")
    assert exc.value.code == "invalid_argument"
    assert "vendor" in str(exc.value) and "id" in str(exc.value)


def test_public_docstrings_present_on_relation_groups_bucket_and_open() -> None:
    for cls in (laceleaf.Relation, laceleaf.Groups, laceleaf.Bucket):
        for name, obj in cls.__dict__.items():
            if name.startswith("_"):
                continue
            target = obj.fget if isinstance(obj, property) else obj
            if callable(target):
                assert inspect.getdoc(target), f"{cls.__name__}.{name} is missing a docstring"
    open_doc = inspect.getdoc(laceleaf.open) or ""
    for param in ("path", "create", "snapshot", "edition", "offline", "models_dir"):
        assert param in open_doc


# ---------------------------------------------------------------------------
# 3. Bucket offline scopes, render_surface, lookup hints, strict=False warning
# ---------------------------------------------------------------------------


def test_bucket_offline_scopes_for_search_plan_and_sync_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models_root = tmp_path / "staged_models"
    (models_root / "demo").mkdir(parents=True)
    seen: dict[str, tuple[bool, Path | None]] = {}

    def record(tag: str) -> None:
        seen[tag] = (offline_mod.is_offline(), offline_mod.model_dir("demo"))

    orig_search = laceleaf.bucket.fts.search_relation
    orig_plan = laceleaf.bucket.runs.plan
    orig_sync = laceleaf.bucket.file_sources.bucket_sync_folder

    def spy_search(*args: Any, **kwargs: Any) -> Any:
        record("search")
        return orig_search(*args, **kwargs)

    def spy_plan(*args: Any, **kwargs: Any) -> Any:
        record("plan")
        return orig_plan(*args, **kwargs)

    def spy_sync(*args: Any, **kwargs: Any) -> Any:
        record("sync_folder")
        return orig_sync(*args, **kwargs)

    monkeypatch.setattr(laceleaf.bucket.fts, "search_relation", spy_search)
    monkeypatch.setattr(laceleaf.bucket.runs, "plan", spy_plan)
    monkeypatch.setattr(laceleaf.bucket.file_sources, "bucket_sync_folder", spy_sync)

    folder = tmp_path / "inbox"
    folder.mkdir()
    (folder / "note.txt").write_text("copper contract", encoding="utf-8")

    @laceleaf.tool(columns={"n": int})
    def count_chars(row: laceleaf.Row) -> dict[str, int]:
        return {"n": len(row["text"])}

    with laceleaf.open(tmp_path / "b", create=True, offline=True, models_dir=models_root) as b:
        b.add_table("notes", [{"id": 1, "text": "copper contract"}], key="id")
        b.search("notes", "copper")
        b.plan(count_chars, over="notes", into="counts")
        b.sync_folder("docs", folder)

    expected = (True, (models_root / "demo").resolve())
    assert seen == {"search": expected, "plan": expected, "sync_folder": expected}


def _make_surface_fixtures(src: Path) -> list[Path]:
    src.mkdir()
    pdf = make_pdf(src / "memo.pdf", ["Page 1", "Page 2"])
    upright = src / "upright.png"
    Image.new("RGB", (40, 20), color=(255, 0, 0)).save(upright)
    rotated = src / "rotated.jpg"
    img = Image.new("RGB", (40, 20), color=(0, 128, 255))
    exif = img.getexif()
    exif[274] = 6  # Rotate 90 CW -> oriented size becomes (20, 40)
    img.save(rotated, exif=exif)
    txt = src / "plain.txt"
    txt.write_text("just text", encoding="utf-8")
    return [pdf, upright, rotated, txt]


def test_bucket_render_surface_pdf_image_exif_errors_and_single_lookup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = tmp_path / "src"
    files = _make_surface_fixtures(src)

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_files("files", files, root=src)
        rows = {r["file"]: r["unit_ref"] for r in b["files"].rows()}
        page2_ref = b.pages("files").filter("page = 2").rows()[0]["unit_ref"]

        # Count _unit_row calls to verify single lookup (no exception-driven fallback).
        lookups = 0
        orig_unit_row = file_sources._unit_row

        def counting_unit_row(*args: Any, **kwargs: Any) -> Any:
            nonlocal lookups
            lookups += 1
            return orig_unit_row(*args, **kwargs)

        monkeypatch.setattr(file_sources, "_unit_row", counting_unit_row)

        p_pdf = b.render_surface(rows["memo.pdf"], dpi=72, page=2)
        assert p_pdf.is_file() and p_pdf.suffix == ".png" and lookups == 1

        p_page = b.render_surface(page2_ref, dpi=72)
        assert p_page == p_pdf and lookups == 2

        p_upright = b.render_surface(rows["upright.png"])
        assert p_upright.is_file() and lookups == 3

        p_rot = b.render_surface(rows["rotated.jpg"])
        assert p_rot.is_file() and p_rot.suffix == ".png" and lookups == 4
        with Image.open(p_rot) as oriented:
            assert oriented.size == (20, 40)

        for ref, kw in ((rows["upright.png"], {"page": 1}), (rows["memo.pdf"], {}), (rows["plain.txt"], {})):
            with pytest.raises(LaceleafError) as exc_bad:
                b.render_surface(ref, **kw)
            assert exc_bad.value.code == "invalid_argument"

        b.snapshot("snap1")

    with laceleaf.open(tmp_path / "b", snapshot="snap1") as b_snap:
        snap_pdf = b_snap.render_surface(rows["memo.pdf"], dpi=72, page=1)
        assert snap_pdf.is_file() and b_snap._scratch_dir is not None
        assert snap_pdf.resolve().is_relative_to(b_snap._scratch_dir.resolve())


def test_bucket_lookup_and_snapshot_unknown_name_hints(tmp_path: Path) -> None:
    bdir = tmp_path / "b"
    with laceleaf.open(bdir, create=True) as b:
        for i in range(25):
            b.add_table(f"table_{i:02d}", [{"id": 1}], key="id")
        b.add_table("invoices", [{"id": 1}], key="id")

        with pytest.raises(LaceleafError) as exc_rel:
            _ = b["invoics"]
        assert exc_rel.value.code == "unknown_name"
        msg = str(exc_rel.value)
        assert "did you mean 'invoices'?" in msg
        assert "(+6 more)" in msg

        b.snapshot("release_v1")

    with pytest.raises(LaceleafError) as exc_snap:
        laceleaf.open(bdir, snapshot="release_v2")
    assert exc_snap.value.code == "unknown_name"
    assert "did you mean 'release_v1'?" in str(exc_snap.value)
    assert "release_v1" in str(exc_snap.value)


def test_bucket_run_strict_false_warns_only_on_total_failure(b: laceleaf.Bucket) -> None:
    b.add_table("items", [{"id": 1}, {"id": 2}], key="id")

    @laceleaf.tool(columns={"v": int})
    def always_fail(row: laceleaf.Row) -> dict[str, int]:
        raise RuntimeError("boom-all")

    @laceleaf.tool(columns={"v": int})
    def partial_fail(row: laceleaf.Row) -> dict[str, int]:
        if row["id"] == 1:
            raise RuntimeError("boom-one")
        return {"v": row["id"]}

    # 100% failure in saved run emits UserWarning with first failure + hint.
    with pytest.warns(UserWarning, match=r"All 2 attempted unit\(s\) failed.*boom-all.*strict=True"):
        res = b.run(always_fail, over="items", into="all_bad")
    assert res.summary.failed == 2 and res.summary.processed == 2

    # 100% failure in unsaved preview also warns.
    with pytest.warns(UserWarning, match=r"All 2 attempted unit\(s\) failed.*boom-all.*raise_for_failures"):
        prev = b.run(always_fail, over="items")
    assert prev.summary.failed == 2

    # Partial failure (1 of 2) does NOT emit the 100%-failure warning.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        part = b.run(partial_fail, over="items", into="partial_out")
    assert part.summary.failed == 1 and part.summary.with_results == 1
    assert not [w for w in caught if issubclass(w.category, UserWarning) and "attempted unit" in str(w.message)]


# ---------------------------------------------------------------------------
# 4. Self-correcting valid-options on lookup & schema errors
# ---------------------------------------------------------------------------


def test_self_correcting_registry_embedder_tool_schema_results_accept_errors(b: laceleaf.Bucket) -> None:
    # _registry.py
    reg: EngineRegistry[EngineRef] = EngineRegistry(
        label="extractor", allowed_options=frozenset(), ref_type=EngineRef
    )
    reg.register("alpha", lambda x: x)
    reg.register("beta", lambda x: x)
    with pytest.raises(LaceleafError) as exc_reg_get:
        reg.get("gamma")
    assert "['alpha', 'beta']" in str(exc_reg_get.value)
    with pytest.raises(LaceleafError) as exc_reg_bind:
        reg.bind(123)
    assert "['alpha', 'beta']" in str(exc_reg_bind.value)

    # embedders.py
    for fn in (
        lambda: embedders.config(engine="missing_emb"),
        lambda: embedders.tag({"engine": "missing_emb"}),
        lambda: embedders.encode({"engine": "missing_emb"}, ["hi"]),
    ):
        with pytest.raises(LaceleafError) as exc_emb:
            fn()
        assert "hash" in str(exc_emb.value) and "e5_small" in str(exc_emb.value)

    # tools.py unknown_setting
    @laceleaf.tool(columns={"v": int})
    def sample_tool(row: laceleaf.Row, threshold: float = 0.5, mode: str = "fast") -> dict[str, int]:
        return {"v": 1}

    b.add_table("items", [{"id": 1, "text": "hello"}], key="id")
    with pytest.raises(LaceleafError) as exc_set:
        b["items"].run(sample_tool(bad_opt=1), into="out")
    assert exc_set.value.code == "unknown_setting"
    assert "['mode', 'threshold']" in str(exc_set.value)

    # table_input.py unsupported column type
    with pytest.raises(LaceleafError) as exc_coltype:
        b.add_table("bad_types", [{"id": 1, "x": 1}], key="id", types={"x": object()})
    assert exc_coltype.value.code == "invalid_argument"
    assert "laceleaf.Citation" in str(exc_coltype.value) and "PyArrow DataType" in str(exc_coltype.value)

    # run/results.py: undeclared columns lists declared columns
    @laceleaf.tool(columns={"a": int, "b": str})
    def bad_undeclared(row: laceleaf.Row) -> dict[str, Any]:
        return {"a": 1, "extra": 2}

    with pytest.raises(LaceleafError) as exc_und:
        b["items"].run(bad_undeclared, into="u1", strict=True)
    assert "declared columns" in str(exc_und.value) and "'a'" in str(exc_und.value) and "'b'" in str(exc_und.value)

    # run/results.py: non-citation column explains declaring {col: laceleaf.Citation}
    @laceleaf.tool(columns={"proof": str})
    def bad_cite_col(row: laceleaf.Row) -> dict[str, Any]:
        return {"proof": row.cite("hello", field="text")}

    with pytest.raises(LaceleafError) as exc_cite:
        b["items"].run(bad_cite_col, into="u2", strict=True)
    assert "laceleaf.Citation" in str(exc_cite.value) and "'proof'" in str(exc_cite.value)

    # run/results.py: cast error includes expected type and inner exception
    @laceleaf.tool(columns={"count": int})
    def bad_cast(row: laceleaf.Row) -> dict[str, Any]:
        return {"count": "not_an_int"}

    with pytest.raises(LaceleafError) as exc_cast:
        b["items"].run(bad_cast, into="u3", strict=True)
    assert "expected int" in str(exc_cast.value) and "not_an_int" in str(exc_cast.value)

    # run/accept.py: unknown_name + available layers
    @laceleaf.tool(columns={"v": int})
    def ok_tool(row: laceleaf.Row) -> dict[str, int]:
        return {"v": row["id"]}

    b["items"].run(ok_tool, into="good_layer", strict=True)
    with pytest.raises(LaceleafError) as exc_acc:
        b.accept_changes("no_such_layer")
    assert exc_acc.value.code == "unknown_name"
    assert "good_layer" in str(exc_acc.value)


# ---------------------------------------------------------------------------
# 5. CLI AX upgrades
# ---------------------------------------------------------------------------


def test_cli_offline_scope_no_env_mutation_and_help_strings(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(offline_mod.ENV_OFFLINE, raising=False)
    monkeypatch.delenv(offline_mod.ENV_MODELS_DIR, raising=False)

    bucket = str(tmp_path / "cli_b")
    models_dir = tmp_path / "models"
    models_dir.mkdir()

    code, out, err = _run_cli(capsys, ["--offline", "--models-dir", str(models_dir), "init", bucket])
    assert code == 0 and err == ""
    assert offline_mod.ENV_OFFLINE not in os.environ
    assert offline_mod.ENV_MODELS_DIR not in os.environ

    # Verify concise help strings on subcommands.
    parser = cli._build_parser()
    for argv, needles in (
        (["run", "--help"], ["--over", "pages:<collection>", "--into", "--using", "--reference", "--setting", "--batch", "--parallel", "--strict"]),
        (["add-table", "--help"], ["--key", "--replace"]),
        (["add-files", "--help"], ["--root"]),
        (["sql", "--help"], ["--param", "--json", "--csv"]),
        (["ui", "copy", "--help"], ["Light DOM", "citation"]),
        (["models", "prefetch", "--help"], ["manifest.json", "e5"]),
    ):
        with pytest.raises(SystemExit) as se:
            parser.parse_args(argv)
        assert se.value.code == 0
        help_out = capsys.readouterr().out
        for needle in needles:
            assert needle in help_out, f"{needle!r} missing from `laceleaf {' '.join(argv)}`"


def test_cli_over_prefix_strict_read_json_and_structured_json_errors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bucket = str(tmp_path / "b")
    assert cli.main(["init", bucket]) == 0
    capsys.readouterr()

    pdf = make_pdf(tmp_path / "doc.pdf", ["Acme paid 500 dollars"])
    assert cli.main(["add-files", bucket, "docs", str(pdf)]) == 0
    capsys.readouterr()

    tools_py = tmp_path / "cli_tools.py"
    tools_py.write_text(
        """
import laceleaf

@laceleaf.tool(columns={"word": str})
def grab(page):
    return {"word": "Acme", "cite": page.cite("Acme")}

@laceleaf.tool(columns={"word": str})
def fail_all(page):
    raise RuntimeError("strict boom")
""",
        encoding="utf-8",
    )

    # Unsupported --over prefix raises invalid_argument listing supported forms.
    code, out, err = _run_cli(
        capsys,
        ["plan", bucket, f"{tools_py}:grab", "--over", "frames:videos:1", "--into", "out"],
    )
    assert code == 1
    assert "error [invalid_argument]:" in err
    assert "unsupported --over prefix 'frames'" in err
    assert "pages:<collection>" in err and "clips:<collection>:<seconds>" in err

    # --strict aborts on first unit failure with LaceleafError.
    code, out, err = _run_cli(
        capsys,
        ["run", bucket, f"{tools_py}:fail_all", "--over", "pages:docs", "--into", "bad_out", "--strict"],
    )
    assert code == 1
    assert "strict boom" in err

    # Successful run + `laceleaf read --json` aligned with Citation.to_dict(chain=False, highlights=True).
    code, out, err = _run_cli(
        capsys,
        ["run", bucket, f"{tools_py}:grab", "--over", "pages:docs", "--into", "hits", "--strict"],
    )
    assert code == 0

    code, out, err = _run_cli(capsys, ["sql", bucket, "SELECT cite FROM hits", "--json"])
    assert code == 0
    raw_cite = json.loads(out)[0]["cite"]
    cite_ref = raw_cite[0] if isinstance(raw_cite, list) else raw_cite

    code, out, err = _run_cli(capsys, ["read", bucket, cite_ref, "--json"])
    assert code == 0
    payload = json.loads(out)
    assert payload["ref"] == cite_ref
    assert payload["status"] == "located"
    assert payload["file"] == "doc.pdf"
    assert payload["page"] == 1
    assert payload["quote"] == "Acme"
    assert payload["surface"] is not None and payload["surface"]["page"] == 1
    assert isinstance(payload["highlights"], list) and len(payload["highlights"]) == 1

    # Structured JSON error on stderr when --json is passed.
    code, out, err = _run_cli(capsys, ["sql", bucket, "DELETE FROM docs", "--json"])
    assert code == 1 and out == ""
    err_obj = json.loads(err)
    assert err_obj["error"]["code"] == "read_only"
    assert "SELECT" in err_obj["error"]["message"]
    assert not err_obj["error"]["message"].startswith("[read_only]")

    code, out, err = _run_cli(capsys, ["read", bucket, "docs:999p1.0#0-1", "--json"])
    assert code == 1 and out == ""
    err_obj = json.loads(err)
    assert "code" in err_obj["error"] and "message" in err_obj["error"]
    assert not err_obj["error"]["message"].startswith("[")


# ---------------------------------------------------------------------------
# 6. Iteration 2 AX fixes: dir(laceleaf), __version__, private docstrings,
#    open() hints, Relation.count(), LaceleafError.__str__(), derived render_page
# ---------------------------------------------------------------------------


def test_clean_dir_laceleaf_and_version() -> None:
    assert dir(laceleaf) == sorted(set(laceleaf.__all__))
    assert "__version__" in laceleaf.__all__
    assert "__version__" in dir(laceleaf)
    assert isinstance(laceleaf.__version__, str) and bool(laceleaf.__version__)
    for internal in ("pdf_ops", "units", "cache", "blobs", "core", "duck", "catalog", "file_sources", "schema", "refs"):
        assert internal not in dir(laceleaf)


def test_internal_modules_marked_private_in_docstrings() -> None:
    import laceleaf.media.byte_facts as cache_mod
    import laceleaf.pdfs.ops as pdf_ops_mod
    import laceleaf.units as units_mod
    import laceleaf.units.pdf_geometry as pdf_geom_mod

    expected_prefix = (
        "Internal module. Do not import directly; use the public laceleaf.Bucket API instead (see help(laceleaf))."
    )
    for mod in (pdf_ops_mod, units_mod, pdf_geom_mod, cache_mod):
        doc = (mod.__doc__ or "").strip()
        assert doc.startswith(expected_prefix), f"{mod.__name__} docstring missing private header: {doc!r}"


def test_open_bucket_not_found_self_correcting_hints(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist"
    with pytest.raises(LaceleafError) as exc_dir:
        laceleaf.open(missing)
    assert exc_dir.value.code == "bucket_not_found"
    assert exc_dir.value.message.startswith(f"no laceleaf bucket at {missing}")
    assert f"b = laceleaf.open({str(missing)!r}, create=True)" in exc_dir.value.message
    assert "b.add_files('files', 'docs/*.pdf')" in exc_dir.value.message
    assert "laceleaf_tools.read_pages(b, 'files')" in exc_dir.value.message
    assert "laceleaf_tools.read_pages(b, 'files'), and b['page_text'].search(" in exc_dir.value.message
    assert "b['page_text'].search(query, snippets=True, highlights=True)" in exc_dir.value.message
    assert "help(laceleaf.open)" in exc_dir.value.message

    pdf = make_pdf(tmp_path / "report.pdf", ["Hello world"])
    for create in (False, True):
        with pytest.raises(LaceleafError) as exc_file:
            laceleaf.open(pdf, create=create)
        assert exc_file.value.code == "bucket_not_found"
        assert exc_file.value.message == (
            "laceleaf.open opens a bucket directory, not a document. To read report.pdf: "
            f"b = laceleaf.open('project.bucket', create=True); b.add_files('files', {str(pdf)!r}); "
            "laceleaf_tools.read_pages(b, 'files'); "
            "hits = b['page_text'].search(query, snippets=True, highlights=True).rows() (see help(laceleaf.open))"
        )


def test_laceleaf_tools_and_ui_dir_and_docstrings() -> None:
    import laceleaf_tools

    tools_dir = dir(laceleaf_tools)
    assert tools_dir == sorted(set(laceleaf_tools.__all__))
    assert "read_pages" in tools_dir and "ocr_pages" in tools_dir
    for leaked in ("_e5", "_ocr", "audio", "e5", "mentions"):
        assert leaked not in tools_dir
    assert callable(laceleaf_tools.ocr) and laceleaf_tools.ocr.__name__ == "ocr"
    assert "laceleaf_tools.read_pages" in (laceleaf_tools.__doc__ or "")
    assert "highlights=True" in (laceleaf_tools.__doc__ or "")

    ui_dir = dir(laceleaf.ui)
    assert ui_dir == sorted(set(laceleaf.ui.__all__))
    assert "handle_http" in ui_dir and "page_url" in ui_dir
    assert "routes" not in ui_dir
    assert "ui.handle_http" in (laceleaf.ui.__doc__ or "")
    assert "laceleaf-page-viewer" in (laceleaf.ui.__doc__ or "")


def test_relation_count_zero_arg_and_column_delegation(b: laceleaf.Bucket) -> None:
    b.add_table(
        "items",
        [
            {"id": 1, "note": "alpha"},
            {"id": 2, "note": None},
            {"id": 3, "note": "gamma"},
        ],
        key="id",
    )
    rel = b["items"]
    assert rel.count() == 3
    assert type(rel.count()) is int
    assert rel.filter("id > 1").count() == 2
    assert rel.filter("id > 99").count() == 0

    star_rel = rel.count("*")
    assert isinstance(star_rel, laceleaf.Relation)
    assert star_rel.fetchone() == (3,)

    col_rel = rel.count("note")
    assert isinstance(col_rel, laceleaf.Relation)
    assert col_rel.fetchone() == (2,)
    assert len(col_rel.rows()) == 1

    with pytest.raises(LaceleafError) as exc_bad:
        rel.count("no_such_col")
    assert exc_bad.value.code == "invalid_sql"


def test_laceleaf_error_str_includes_code_and_envelopes_stay_clean(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    err = LaceleafError("unknown_name", "missing relation")
    assert err.code == "unknown_name"
    assert err.message == "missing relation"
    assert str(err) == "[unknown_name] missing relation"

    code_only = LaceleafError("gone")
    assert code_only.message == "gone"
    assert str(code_only) == "gone"
    assert str(LaceleafError("gone", "gone")) == "gone"

    # CLI plain text stderr does not double-print [code].
    code, _, stderr = _run_cli(capsys, ["status", str(tmp_path / "missing_bucket")])
    assert code == 1
    assert "error [bucket_not_found]: no laceleaf bucket at" in stderr
    assert "[bucket_not_found]: [bucket_not_found]" not in stderr


def test_render_page_and_surface_accept_derived_unit_refs_and_citations(tmp_path: Path) -> None:
    import laceleaf_tools

    src = tmp_path / "src"
    src.mkdir()
    pdf = make_pdf(
        src / "contract.pdf",
        [
            "Page one introductory summary for Acme Holdings.",
            "Page two payment schedule for Acme Holdings totaling 500 dollars.",
        ],
    )

    @laceleaf.tool(columns={"entity": str})
    def extract_acme(row: laceleaf.Row) -> list[dict[str, Any]]:
        if "schedule" not in row["text"]:
            return []
        return [{"entity": "Acme Holdings", "cite": row.cite("Acme Holdings", field="text")}]

    bdir = tmp_path / "b"
    with laceleaf.open(bdir, create=True) as b:
        b.add_files("files", [pdf], root=src)
        laceleaf_tools.read_pages(b, "files", ocr=None)
        b["page_text"].run(extract_acme, into="mentions", strict=True)

        hit = b["page_text"].filter("page = 2").rows()[0]
        assert hit["unit_ref"].startswith("page_text_embedded:")

        # 1) Derived unit_ref on render_page (with and without matching page=) and render_surface.
        expected_png = b.render_page(hit["input_unit_ref"], dpi=72)
        assert b.render_page(hit["unit_ref"], dpi=72) == expected_png
        assert b.render_page(hit["unit_ref"], dpi=72, page=hit["page"]) == expected_png
        assert b.render_surface(hit["unit_ref"], dpi=72) == expected_png

        # 2) Citation objects (page-level from read_pages and multi-hop from mentions).
        page_cite = hit["cite"][0]
        assert isinstance(page_cite, laceleaf.Citation)
        assert b.render_page(page_cite, dpi=72) == expected_png
        assert b.render_surface(page_cite, dpi=72) == expected_png

        mention = b["mentions"].rows()[0]
        assert mention["unit_ref"].startswith("mentions:")
        assert b.render_page(mention["unit_ref"], dpi=72) == expected_png
        assert b.render_surface(mention["unit_ref"], dpi=72) == expected_png
        assert b.render_page(mention["cite"][0], dpi=72) == expected_png
        assert b.render_surface(mention["cite"][0], dpi=72) == expected_png

        # File-level Citation carrying location.page (unit_ref has no p<N>) preserves location.page.
        pdf_file_ref = b["files"].filter("file = 'contract.pdf'").rows()[0]["unit_ref"]
        box_cite = laceleaf.Citation(
            ref=f"{pdf_file_ref}#b:p2:000000000000",
            unit_ref=pdf_file_ref,
            found_in="contract.pdf",
            location=laceleaf.Box(0.1, 0.1, 0.9, 0.9, page=2),
        )
        assert b.render_page(box_cite, dpi=72) == expected_png
        assert b.render_surface(box_cite, dpi=72) == expected_png

        # 3) UI route dispatch with derived unit_ref returns 200 image/png.
        resp = laceleaf.ui.dispatch(b, "GET", f"/laceleaf/page/{hit['unit_ref']}", "dpi=72")
        assert resp is not None and resp.status == 200
        hdrs = {k.lower(): v for k, v in resp.headers}
        assert hdrs["content-type"] == "image/png"
        assert resp.to_bytes().startswith(b"\x89PNG\r\n\x1a\n")

        b.snapshot("snap_derived")

    # Works cleanly on read-only snapshot handles too.
    with laceleaf.open(bdir, snapshot="snap_derived") as b_snap:
        snap_png = b_snap.render_page(hit["unit_ref"], dpi=72)
        assert snap_png.is_file()
        assert bdir.resolve() not in snap_png.resolve().parents
        assert b_snap.render_surface(mention["unit_ref"], dpi=72) == snap_png


def test_render_page_and_surface_derived_image_and_error_cases(tmp_path: Path) -> None:
    import laceleaf_tools

    src = tmp_path / "src"
    src.mkdir()
    pdf = make_pdf(src / "memo.pdf", ["Page one.", "Page two."])
    img_path = src / "badge.png"
    Image.new("RGB", (32, 16), color=(10, 200, 30)).save(img_path)
    linked_pdf = make_pdf(src / "linked.pdf", ["Linked page content for copy false check."])

    @laceleaf.tool(columns={"tag": str})
    def tag_image(f: laceleaf.File) -> dict[str, str]:
        return {"tag": f.file}

    @laceleaf.tool(columns={"val": int})
    def score_item(row: laceleaf.Row) -> dict[str, int]:
        return {"val": int(row["id"]) * 10}

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_files("files", [pdf, img_path], root=src)
        b.add_files("linked_col", [linked_pdf], root=src, copy=False)
        b.add_table("items", [{"id": 1}], key="id")
        b["items"].run(score_item, into="item_scores", strict=True)
        laceleaf_tools.read_pages(b, "files", ocr=None)
        laceleaf_tools.read_pages(b, "linked_col", into="linked_text", ocr=None)
        b["files"].filter("kind = 'image'").run(tag_image, into="img_tags", strict=True)

        hit = b["page_text"].filter("page = 2").rows()[0]
        # Mismatched page= raises invalid_argument on both render_page and render_surface.
        for fn in (b.render_page, b.render_surface):
            with pytest.raises(LaceleafError) as exc_mismatch:
                fn(hit["unit_ref"], dpi=72, page=1)
            assert exc_mismatch.value.code == "invalid_argument"

        # Derived layer over a standalone image renders cleanly via render_surface.
        img_derived_ref = b["img_tags"].rows()[0]["unit_ref"]
        assert b.render_surface(img_derived_ref).is_file()

        # Unknown refs (missing layer, missing row, table-backed derived layer) raise unknown_ref.
        table_derived_ref = b["item_scores"].rows()[0]["unit_ref"]
        for bad_ref in ("no_such_layer:1.0", "page_text_embedded:99999.0", table_derived_ref):
            with pytest.raises(LaceleafError) as exc_unk:
                b.render_page(bad_ref, dpi=72)
            assert exc_unk.value.code == "unknown_ref"

        # Gone copy=False blob through derived ref raises gone.
        linked_hit = b["linked_text"].rows()[0]
        linked_pdf.unlink()
        with pytest.raises(LaceleafError) as exc_gone:
            b.render_page(linked_hit["unit_ref"], dpi=72)
        assert exc_gone.value.code == "gone"


def test_bucket_getattr_suggests_bracket_indexing_and_saved_names(tmp_path: Path) -> None:
    bdir = tmp_path / "b"
    with laceleaf.open(bdir, create=True) as b:
        b.add_table("files", [{"id": 1, "name": "a.pdf"}], key="id")
        b.add_table("items", [{"id": 1, "val": 10}], key="id")

        with pytest.raises(AttributeError) as exc_exact:
            _ = b.files
        msg = str(exc_exact.value)
        assert "did you mean b['files']?" in msg
        assert "'files'" in msg and "'items'" in msg

        with pytest.raises(AttributeError) as exc_miss:
            _ = b.filez
        miss_msg = str(exc_miss.value)
        assert "b[name]" in miss_msg
        assert "'files'" in miss_msg

        # Dunder/private attributes stay standard AttributeError without bucket lookup.
        with pytest.raises(AttributeError) as exc_priv:
            _ = b._not_a_real_private_attr
        assert "did you mean" not in str(exc_priv.value)

    # Closed bucket still raises clean AttributeError (not LaceleafError("closed")).
    with pytest.raises(AttributeError):
        _ = b.files


def test_bucket_busy_names_holder_pid_and_recovery_options(tmp_path: Path) -> None:
    bdir = tmp_path / "busy_bkt"
    with laceleaf.open(bdir, create=True, lock_timeout=0.0) as b1, laceleaf.open(bdir, lock_timeout=0.0) as b2:
        # 1) Same-process holder on whole-bucket worker lock.
        with b1.catalog.worker_lock(timeout=0.0):
            with pytest.raises(LaceleafError) as exc_self, b2.catalog.worker_lock(timeout=0.0):
                pass
            assert exc_self.value.code == "bucket_busy"
            msg = exc_self.value.message
            assert f"pid {os.getpid()} (this process)" in msg
            assert "snapshot=" in msg
            assert "lock_timeout=" in msg

        # 2) Same-process holder on per-layer lock.
        with b1.catalog.worker_lock(timeout=0.0, layer="page_text"):
            with pytest.raises(LaceleafError) as exc_layer, b2.catalog.worker_lock(timeout=0.0, layer="page_text"):
                pass
            assert exc_layer.value.code == "bucket_busy"
            lmsg = exc_layer.value.message
            assert "page_text" in lmsg
            assert f"pid {os.getpid()} (this process)" in lmsg
            assert "lock_timeout=" in lmsg

        # 3) Another-process holder on worker lock.
        repo_src = str(Path(__file__).resolve().parents[1] / "src")
        env = {**os.environ, "PYTHONPATH": repo_src}
        holder = subprocess.Popen(
            [
                sys.executable,
                "-c",
                (
                    "import sys, time, laceleaf; "
                    f"b = laceleaf.open({str(bdir)!r}, lock_timeout=0.0); "
                    "cm = b.catalog.worker_lock(timeout=0.0); cm.__enter__(); "
                    "print('LOCKED', flush=True); time.sleep(30)"
                ),
            ],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            assert holder.stdout is not None
            assert holder.stdout.readline().strip() == "LOCKED"
            with pytest.raises(LaceleafError) as exc_other, b1.catalog.worker_lock(timeout=0.0):
                pass
            assert exc_other.value.code == "bucket_busy"
            omsg = exc_other.value.message
            assert f"pid {holder.pid} (another process)" in omsg
            assert "stop the other server" in omsg
            assert "lock_timeout=" in omsg
        finally:
            holder.terminate()
            holder.wait(timeout=5)


def test_bucket_is_busy_probes_bucket_and_layer_locks(tmp_path: Path) -> None:
    bdir = tmp_path / "probe_bkt"
    with laceleaf.open(bdir, create=True) as b1, laceleaf.open(bdir) as b2:
        assert b1.is_busy() is False
        assert b1.is_busy("page_text_ocr") is False

        # Whole-bucket lock makes both is_busy() and any layer busy.
        with b1.catalog.worker_lock(timeout=0.0):
            assert b2.is_busy() is True
            assert b2.is_busy("page_text_ocr") is True
            assert b2.is_busy("embeddings") is True
        assert b2.is_busy() is False

        # Per-layer lock makes is_busy() and that layer busy, while another layer stays free.
        with b1.catalog.worker_lock(timeout=0.0, layer="page_text_ocr"):
            assert b2.is_busy() is True
            assert b2.is_busy("page_text_ocr") is True
            assert b2.is_busy("embeddings") is False
        assert b2.is_busy() is False
        assert b2.is_busy("page_text_ocr") is False

        # Works cleanly from a read-only snapshot handle too.
        b1.snapshot("s1")
        with laceleaf.open(bdir, snapshot="s1") as b_snap:
            assert b_snap.is_busy() is False
            with b1.catalog.worker_lock(timeout=0.0, layer="page_text_ocr"):
                assert b_snap.is_busy() is True
                assert b_snap.is_busy("page_text_ocr") is True
                assert b_snap.is_busy("other") is False

        # Cross-process layer holder is detected and clears on exit.
        repo_src = str(Path(__file__).resolve().parents[1] / "src")
        env = {**os.environ, "PYTHONPATH": repo_src}
        holder = subprocess.Popen(
            [
                sys.executable,
                "-c",
                (
                    "import time, laceleaf; "
                    f"b = laceleaf.open({str(bdir)!r}, lock_timeout=0.0); "
                    "cm = b.catalog.worker_lock(timeout=0.0, layer='page_text_ocr'); cm.__enter__(); "
                    "print('LOCKED', flush=True); time.sleep(30)"
                ),
            ],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            assert holder.stdout is not None
            assert holder.stdout.readline().strip() == "LOCKED"
            assert b1.is_busy() is True
            assert b1.is_busy("page_text_ocr") is True
            assert b1.is_busy("embeddings") is False
        finally:
            holder.terminate()
            holder.wait(timeout=5)
        assert b1.is_busy() is False

        with pytest.raises(LaceleafError) as exc_bad:
            b1.is_busy("   ")
        assert exc_bad.value.code == "invalid_argument"

    with pytest.raises(LaceleafError) as exc_closed:
        b1.is_busy()
    assert exc_closed.value.code == "closed"
