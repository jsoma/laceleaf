"""End-to-end tests for the laceleaf CLI."""
import csv
import io
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from conftest import make_pdf, make_wav

import laceleaf
from laceleaf import cli
from laceleaf.units import WholeUnit


def _run_cli(capsys, argv):
    code = cli.main(argv)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_end_to_end_cli_workflow(tmp_path, capsys):
    bucket = str(tmp_path / "work")

    # 1. init + empty status
    code, out, err = _run_cli(capsys, ["init", bucket])
    assert code == 0 and err == ""
    assert str((tmp_path / "work").resolve()) in out

    code, out, err = _run_cli(capsys, ["status", bucket])
    assert code == 0 and "(empty)" in out

    # 2. add-table (append + replace)
    csv_path = tmp_path / "watchlist.csv"
    csv_path.write_text("id,term\n1,Acme\n2,Beacon\n", encoding="utf-8")
    code, out, err = _run_cli(capsys, ["add-table", bucket, "watchlist", str(csv_path), "--key", "id"])
    assert code == 0 and "2 added" in out

    csv_path.write_text("id,term\n1,Acme\n3,Cobalt\n", encoding="utf-8")
    code, out, err = _run_cli(capsys, ["add-table", bucket, "watchlist", str(csv_path), "--key", "id", "--replace"])
    assert code == 0 and "1 added, 0 changed, 1 unchanged, 1 removed" in out

    # 3. add-files with PDFs and --root
    docs_root = tmp_path / "docs_src"
    (docs_root / "sub").mkdir(parents=True)
    pdf1 = make_pdf(docs_root / "sub" / "a.pdf", ["Acme signed the deal", "Nothing to see here"])
    pdf2 = make_pdf(docs_root / "b.pdf", ["Cobalt paid the invoice"])
    code, out, err = _run_cli(
        capsys,
        ["add-files", bucket, "docs", str(pdf1), str(pdf2), "--root", str(docs_root)],
    )
    assert code == 0 and "2 added" in out

    # 4. tool script with constant + helper (F6), --over pages:<col>, --setting, --reference, --using
    tools_py = tmp_path / "tools.py"
    tools_py.write_text(
        """
import laceleaf

TAG = "v1"


def _fmt(term):
    return f"{TAG}:{term}"


@laceleaf.tool(columns={"term": str, "score": float, "strict": bool, "tags": list[str]})
def find_terms(page, min_score=0.5, strict=False, tags=None):
    text = page.text()
    terms = [r[0] for r in page.reference["watchlist"].project("term").fetchall()]
    for term in terms:
        if term in text:
            yield {
                "term": _fmt(term),
                "score": float(min_score),
                "strict": strict,
                "tags": list(tags or []),
                "cite": page.cite(term),
            }


@laceleaf.tool(columns={"label": str})
def enrich(page):
    for hit in page.using["hits"]:
        if "fail_me" in hit["term"]:
            raise RuntimeError("boom")
        yield {"label": hit["term"].upper()}
""",
        encoding="utf-8",
    )

    spec_find = f"{tools_py}:find_terms"
    spec_enrich = f"{tools_py}:enrich"

    # plan before run
    code, out, err = _run_cli(
        capsys,
        [
            "plan", bucket, spec_find,
            "--over", "pages:docs",
            "--into", "hits",
            "--reference", "watchlist",
            "--setting", "min_score=0.85",
            "--setting", "strict=true",
            "--setting", 'tags=["lead","urgent"]',
        ],
    )
    assert code == 0 and "hits: 3 to run" in out

    # run
    code, out, err = _run_cli(
        capsys,
        [
            "run", bucket, spec_find,
            "--over", "pages:docs",
            "--into", "hits",
            "--reference", "watchlist",
            "--setting", "min_score=0.85",
            "--setting", "strict=true",
            "--setting", 'tags=["lead","urgent"]',
        ],
    )
    assert code == 0 and "hits: 3 processed (2 with results, 1 nothing found, 0 failed)" in out

    # Verify F6 constant tracking works when loaded via file path
    tools_py.write_text(tools_py.read_text(encoding="utf-8").replace('TAG = "v1"', 'TAG = "v2"'), encoding="utf-8")
    code, out, err = _run_cli(
        capsys,
        [
            "plan", bucket, spec_find,
            "--over", "pages:docs",
            "--into", "hits",
            "--reference", "watchlist",
            "--setting", "min_score=0.85",
            "--setting", "strict=true",
            "--setting", 'tags=["lead","urgent"]',
        ],
    )
    assert code == 0 and "3 rerun (tool changed)" in out and "notice:" in out and "TAG" in out

    # run replaces results with the new TAG ("v2")
    code, out, err = _run_cli(
        capsys,
        [
            "run", bucket, spec_find,
            "--over", "pages:docs",
            "--into", "hits",
            "--reference", "watchlist",
            "--setting", "min_score=0.85",
            "--setting", "strict=true",
            "--setting", 'tags=["lead","urgent"]',
        ],
    )
    assert code == 0 and "hits: 3 processed (2 with results, 1 nothing found, 0 failed)" in out

    # Downstream layer with --using
    code, out, err = _run_cli(
        capsys,
        ["run", bucket, spec_enrich, "--over", "pages:docs", "--into", "enriched", "--using", "hits"],
    )
    assert code == 0 and "enriched: 3 processed (2 with results, 1 nothing found, 0 failed)" in out

    # 5. sql: plain, --json, --csv, --param
    code, out, err = _run_cli(
        capsys,
        ["sql", bucket, "SELECT term, score, strict, tags, cite FROM hits WHERE score >= $min ORDER BY term", "--param", "min=0.8"],
    )
    assert code == 0
    assert "v2:Acme" in out and "v2:Cobalt" in out

    code, out, err = _run_cli(
        capsys,
        ["sql", bucket, "SELECT term, score, strict, tags, cite FROM hits WHERE term = $t", "--param", "t=v2:Acme", "--json"],
    )
    assert code == 0
    rows = json.loads(out)
    assert len(rows) == 1
    assert rows[0]["term"] == "v2:Acme"
    assert rows[0]["score"] == 0.85
    assert rows[0]["strict"] is True
    assert rows[0]["tags"] == ["lead", "urgent"]
    acme_cite = rows[0]["cite"]

    code, out, err = _run_cli(
        capsys,
        ["sql", bucket, "SELECT term, score FROM hits ORDER BY term", "--csv"],
    )
    assert code == 0
    parsed_csv = list(csv.reader(io.StringIO(out)))
    assert parsed_csv == [["term", "score"], ["v2:Acme", "0.85"], ["v2:Cobalt", "0.85"]]

    # 6. read live citation (plain and --json)
    code, out, err = _run_cli(capsys, ["read", bucket, acme_cite])
    assert code == 0
    assert "found_in: sub/a.pdf" in out
    assert "page 1" in out
    assert "quote: Acme" in out

    code, out, err = _run_cli(capsys, ["read", bucket, acme_cite, "--json"])
    assert code == 0
    cite_json = json.loads(out)
    assert cite_json["found_in"] == "sub/a.pdf"
    assert cite_json["page"] == 1
    assert cite_json["quote"] == "Acme"

    # 7. save-view + status (including broken view after dropping upstream)
    code, out, err = _run_cli(capsys, ["save-view", bucket, "top_hits", "SELECT term, cite FROM hits"])
    assert code == 0 and "saved view top_hits" in out

    code, out, err = _run_cli(capsys, ["status", bucket])
    assert code == 0
    assert "watchlist: 2 rows" in out
    assert "docs: 2 files" in out
    assert "hits: 2 results (done: 2, nothing_found: 1)" in out
    assert "enriched: 2 results (done: 2, nothing_found: 1)" in out
    assert "top_hits" in out

    # 8. drop-files invalidates citation -> read returns gone exit code 1
    code, out, err = _run_cli(capsys, ["drop-files", bucket, "docs", "sub/a.pdf"])
    assert code == 0 and "1 removed" in out

    code, out, err = _run_cli(capsys, ["read", bucket, acme_cite])
    assert code == 1 and "error [gone]:" in err

    # 9. Drop layers and saved views in dependency order.
    code, out, err = _run_cli(capsys, ["drop", bucket, "enriched"])
    assert code == 0 and "dropped enriched" in out

    code, out, err = _run_cli(capsys, ["drop", bucket, "hits"])
    assert code != 0 and "top_hits" in err

    code, out, err = _run_cli(capsys, ["drop", bucket, "top_hits"])
    assert code == 0 and "dropped top_hits" in out

    code, out, err = _run_cli(capsys, ["drop", bucket, "hits"])
    assert code == 0 and "dropped hits" in out


def test_cli_clips_module_import_failures_and_errors(tmp_path, capsys, monkeypatch):
    bucket = str(tmp_path / "b")
    assert cli.main(["init", bucket]) == 0
    capsys.readouterr()

    # Media file + clips:<col>:<seconds> + importable module:func + failures printing
    wav = make_wav(tmp_path / "call.wav", 4.0)
    assert cli.main(["add-files", bucket, "audio", str(wav)]) == 0
    capsys.readouterr()

    mod_dir = tmp_path / "pkg"
    mod_dir.mkdir()
    (mod_dir / "my_tools.py").write_text(
        """
import laceleaf

@laceleaf.tool(columns={"note": str})
def scan_clip(clip):
    if clip.t0 >= 2.0:
        raise ValueError("bad window")
    return {"note": f"{clip.t0}-{clip.t1}", "cite": clip.cite("ok")}
""",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(mod_dir))

    code, out, err = _run_cli(
        capsys,
        ["run", bucket, "my_tools:scan_clip", "--over", "clips:audio:2", "--into", "clips_out"],
    )
    assert code == 1
    assert "clips_out: 2 processed (1 with results, 0 nothing found, 1 failed)" in out
    assert "failures:" in out and "ValueError: bad window" in out

    # Read time citation (has path and t0..t1)
    with laceleaf.open(bucket) as b:
        cite = b.sql("SELECT cite FROM clips_out").fetchone()[0]
    code, out, err = _run_cli(capsys, ["read", bucket, cite])
    assert code == 0 and "0.0..2.0s" in out and "path:" in out

    # Error handling: missing bucket, bad tool_spec, bad --setting, bad SQL
    code, out, err = _run_cli(capsys, ["status", str(tmp_path / "missing")])
    assert code == 1 and "error [bucket_not_found]:" in err

    code, out, err = _run_cli(capsys, ["plan", bucket, "no_colon", "--over", "audio", "--into", "x"])
    assert code == 1 and "error [invalid_argument]:" in err

    code, out, err = _run_cli(capsys, ["plan", bucket, "my_tools:missing_fn", "--over", "audio", "--into", "x"])
    assert code == 1 and "error [invalid_argument]:" in err

    code, out, err = _run_cli(capsys, ["sql", bucket, "DELETE FROM audio"])
    assert code == 1 and "error [read_only]:" in err

    code, out, err = _run_cli(capsys, ["sql", bucket, "SELECT 1", "--param", "badparam"])
    assert code == 1 and "error [invalid_argument]:" in err


def test_cli_read_bbox_forward_compat(tmp_path, capsys, monkeypatch):
    bucket = str(tmp_path / "b")
    assert cli.main(["init", bucket]) == 0
    capsys.readouterr()

    fake = laceleaf.Citation(
        ref="docs:1p1.0#b:0.1,0.2,0.8,0.35:abcdef012345",
        unit_ref="docs:1p1.0",
        found_in="scan.pdf",
        location=laceleaf.Box(0.1, 0.2, 0.8, 0.35, page=1, width=612.0, height=792.0),
        quote="figure 1",
        parent="raw:1p3.0#0-50",
        _path="/tmp/blob.pdf",
    )
    monkeypatch.setattr(laceleaf.Bucket, "read", lambda self, ref: fake)

    code, out, err = _run_cli(capsys, ["read", bucket, fake.ref])
    assert code == 0
    assert "bbox (0.1, 0.2, 0.8, 0.35) (612.0x792.0)" in out
    assert "parent: raw:1p3.0#0-50" in out
    assert "path: /tmp/blob.pdf" in out

    code, out, err = _run_cli(capsys, ["read", bucket, fake.ref, "--json"])
    assert code == 0
    data = json.loads(out)
    assert data["bbox"] == [0.1, 0.2, 0.8, 0.35]
    assert data["width"] == 612.0 and data["height"] == 792.0


def test_cli_subprocess_module_invocation(tmp_path):
    bucket = str(tmp_path / "subproc_bucket")
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}

    res = subprocess.run(
        [sys.executable, "-m", "laceleaf.cli", "init", bucket],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert res.returncode == 0
    assert str((tmp_path / "subproc_bucket").resolve()) in res.stdout

    bad = subprocess.run(
        [sys.executable, "-m", "laceleaf.cli", "status", str(tmp_path / "nope")],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert bad.returncode == 1
    assert "error [bucket_not_found]:" in bad.stderr


def test_python_dash_m_laceleaf_runs_the_cli(tmp_path):
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
    bucket = tmp_path / "m_bucket"
    res = subprocess.run(
        [sys.executable, "-m", "laceleaf", "init", str(bucket)], capture_output=True, text=True, env=env, check=False
    )
    assert res.returncode == 0, res.stderr
    assert str(bucket.resolve()) in res.stdout
    bad = subprocess.run(
        [sys.executable, "-m", "laceleaf", "status", str(tmp_path / "nope")], capture_output=True, text=True, env=env,
        check=False,
    )
    assert bad.returncode == 1 and "error [bucket_not_found]:" in bad.stderr


@laceleaf.tool(columns={"n": "int"})
def _text_size(row):
    return {"n": len(row["text"])}


def test_cli_status_matches_a_recipe_layer_on_its_fallback(tmp_path, capsys):
    path = tmp_path / "bucket"
    with laceleaf.open(path, create=True) as b:
        b.add_table("docs", [{"id": i, "text": "x" * i} for i in range(1, 4)], key="id")
        b.save_view("picks", "SELECT * FROM docs WHERE id < 3")
        b.define("sizes", _text_size, over="picks", where="length(text) > 0")
        b.refresh()
        b.save_view("picks", "SELECT id FROM docs")   # the recipe's where= no longer binds: status falls back
        expected = sorted(b["sizes_status"].project("state").fetchall())
    assert expected == [("done",), ("done",)]
    code, out, _err = _run_cli(capsys, ["status", str(path)])
    assert code == 0
    assert "  sizes: 2 results (done: 2)" in out.splitlines()


@laceleaf.tool(columns={"n": "int"})
def _cite_whole_row(row):
    return {"n": row["id"], "cite": row.cite()}


def test_cli_read_names_a_whole_row_citation(tmp_path, capsys):
    path = tmp_path / "bucket"
    with laceleaf.open(path, create=True) as b:
        b.add_table("people", [{"id": 1, "first": "Ada", "last": "Lovelace"}], key="id")
        b["people"].run(_cite_whole_row, into="cited", strict=True)
        ref = b.sql("SELECT cite FROM cited").fetchone()[0]
        assert type(b.read(ref).location) is WholeUnit
    code, out, _err = _run_cli(capsys, ["read", str(path), ref])
    assert code == 0
    assert "location: whole unit" in out.splitlines()
