"""The editions v0 remote layout: every file under `files/<sha256><suffix>`, a read database for plain DuckDB."""
from __future__ import annotations

import hashlib
import io
import json
import subprocess
import sys
import wave
from pathlib import Path
from typing import Any

import duckdb
import pyarrow as pa
import pytest
from conftest import make_pdf
from test_publish_pull import _desk, _url, page_text

import laceleaf

# Runs with laceleaf unimportable: a reader with plain DuckDB and the published files only.
_PLAIN_READER = r"""
import json, shutil, sys, tempfile
sys.modules["laceleaf"] = None
import duckdb
remote = sys.argv[1]
latest = json.load(open(f"{remote}/latest"))
manifest = json.load(open(f"{remote}/manifests/{latest['manifest']}.json"))
read = manifest["read"]
local = tempfile.mkdtemp() + "/read.duckdb"
shutil.copyfile(f"{remote}/files/{read['file']}", local)
con = duckdb.connect()
con.execute(f"ATTACH '{local}' AS rd (READ_ONLY)")
out = {"views": con.execute("SELECT count(*) FROM duckdb_views() WHERE database_name = 'rd' AND NOT internal").fetchone()[0],
       "functions": con.execute("SELECT count(*) FROM duckdb_functions() WHERE database_name = 'rd'").fetchone()[0],
       "relations": {}}
for name, rel in read["relations"].items():
    schema, _, table = rel["stored"].partition(".")
    sql = f'SELECT * FROM rd."{schema}"."{table}"'
    described = con.execute(f'DESCRIBE rd."{schema}"."{table}"').fetchall()
    columns, types = [d[0] for d in described], [d[1] for d in described]
    rows = sorted(repr(row) for row in con.execute(sql).fetchall())
    out["relations"][name] = {
        "count": con.execute(f"SELECT count(*) FROM ({sql})").fetchone()[0],
        "types": types,
        "columns": columns,
        "rows": rows,
        "cites": {c: sorted(str(v) for (v,) in con.execute(f'SELECT "{c}" FROM ({sql})').fetchall())
                  for c in rel["cite_columns"]},
    }
print(json.dumps(out))
"""


def _plain(remote_dir: Path) -> dict[str, Any]:
    done = subprocess.run([sys.executable, "-I", "-c", _PLAIN_READER, str(remote_dir)],
                          capture_output=True, text=True, cwd=remote_dir)
    assert done.returncode == 0, done.stderr
    return dict(json.loads(done.stdout))


def _manifest(remote_dir: Path) -> dict[str, Any]:
    latest = json.loads((remote_dir / "latest").read_text())
    return dict(json.loads((remote_dir / "manifests" / f"{latest['manifest']}.json").read_text()))


def _keys(remote_dir: Path) -> set[str]:
    return {p.relative_to(remote_dir).as_posix() for p in remote_dir.rglob("*") if p.is_file()}


def _rich(tmp_path: Path) -> laceleaf.Bucket:
    """The desk, plus two projects that bind the same short recipe name, an empty typed table and a vector column."""
    b = _desk(tmp_path)
    b.add_table("empty", [], key="id", types={"id": int, "note": str})
    vecs = pa.array([[0.25, 0.5, 1.0], [2.0, 4.0, 8.0]], pa.list_(pa.float32()))
    b.add_table("vecs", pa.table({"id": [1, 2], "vec": vecs}), key="id")
    for who in ("alice", "bob"):
        p = b.project(who)
        p.define("tag", page_text, over=b.pages("files"))
        p.refresh("tag")
    b.project("alice").define("proofs", first_word, over=b.pages("files"))
    b.project("alice").refresh("proofs")
    b.define("root_proofs", first_word, over=b.pages("files"))
    b.refresh("root_proofs")
    b.run(render, over="files", into="render")   # makes the collection literally named "render.doc"
    return b


@laceleaf.tool(columns={"word": str, "proof": laceleaf.Citation})
def first_word(page: Any) -> dict[str, Any]:
    word = page.text().split()[0]
    return {"word": word, "proof": page.cite(word)}




@laceleaf.tool(columns={"doc": laceleaf.Document})
def render(file: Any) -> dict[str, Any]:
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(b"\x00\x00" * 4000)
    return {"doc": file.new_document(out.getvalue(), name="render.wav")}


def test_plain_duckdb_reads_every_public_relation_like_laceleaf(tmp_path: Path) -> None:
    b = _rich(tmp_path)
    b.publish(_url(tmp_path))
    remote_dir = tmp_path / "remote"
    read = _manifest(remote_dir)["read"]
    assert set(read["relations"]) == set(b.names())
    assert {"alice.tag", "bob.tag", "empty", "vecs", "pages_text", "files", "t", "render.doc", "alice.proofs",
            "root_proofs"} <= set(read["relations"])
    assert read["relations"]["alice.tag"]["stored"] != read["relations"]["bob.tag"]["stored"]
    assert read["relations"]["pages_text"]["cite_columns"] == ["cite"]
    assert read["relations"]["alice.proofs"]["cite_columns"] == ["proof"]
    assert read["relations"]["root_proofs"]["cite_columns"] == ["proof"]
    assert read["relations"]["render.doc"]["stored"] == "main.render.doc"
    assert not read.get("excluded")

    plain = _plain(remote_dir)
    assert plain["views"] == 0 and plain["functions"] == 0
    for name, got in plain["relations"].items():
        rel = b[name]
        assert got["count"] == len(rel.fetchall()), name
        assert got["columns"] == rel.columns, name
        assert got["types"] == [str(t) for t in rel.types], name
        assert got["rows"] == sorted(repr(row) for row in rel.fetchall()), name
        for col, values in got["cites"].items():
            assert values == sorted(str(r[col]) for r in rel.rows(resolve_citations=False)), (name, col)
    assert plain["relations"]["empty"]["count"] == 0
    assert plain["relations"]["empty"]["types"] == ["VARCHAR", "BIGINT", "VARCHAR"]
    vecs = plain["relations"]["vecs"]
    assert dict(zip(vecs["columns"], vecs["types"], strict=True))["vec"] == "FLOAT[]" and vecs["count"] == 2
    assert plain["relations"]["alice.tag"]["count"] == plain["relations"]["bob.tag"]["count"] == 6
    assert plain["relations"]["render.doc"]["count"] == 3
    assert len(plain["relations"]["alice.proofs"]["cites"]["proof"]) == 6
    b.close()


def test_the_remote_holds_only_files_manifests_and_latest(tmp_path: Path) -> None:
    b = _desk(tmp_path)
    b.publish(_url(tmp_path))
    remote_dir = tmp_path / "remote"
    assert {p.name for p in remote_dir.iterdir()} == {"files", "manifests", "latest"}
    manifest = _manifest(remote_dir)
    named = set(manifest["files"].values()) | {manifest["read"]["file"]}
    files = {p.name for p in (remote_dir / "files").iterdir()}
    assert named <= files and {f.rsplit(".", 1)[1] for f in files} == {"pdf", "parquet", "duckdb"}
    for f in (remote_dir / "files").iterdir():
        assert hashlib.sha256(f.read_bytes()).hexdigest() == f.name.partition(".")[0]
    b.close()


def test_republish_is_deterministic_and_sends_only_the_delta(tmp_path: Path) -> None:
    b = _desk(tmp_path)
    url = _url(tmp_path)
    remote_dir = tmp_path / "remote"
    first = b.publish(url)
    root = b.store.root
    b.close()
    again = laceleaf.open(root)   # a fresh handle on the same frozen bucket
    second = again.publish(url)
    assert second["edition"] == first["edition"] and second["sent"] == 0

    before = _keys(remote_dir)
    again.add_files("files", [make_pdf(tmp_path / "new.pdf", ["Invoice 9 total 109"])])
    again.pages("files").run(page_text, into="pages_text")
    third = again.publish(url)
    new = _keys(remote_dir) - before
    assert third["sent"] == len(new) + 1   # and `latest`
    suffixes = sorted(k.rsplit(".", 1)[1] for k in new if k.startswith("files/"))
    assert suffixes.count("pdf") == 1 and suffixes.count("duckdb") == 1 and "parquet" in suffixes
    assert f"manifests/{third['edition']}.json" in new
    with laceleaf.open(url, cache=tmp_path / "cache") as copy:
        assert copy.sql("SELECT count(*) FROM pages_text").fetchone() == (7,)
    again.close()


def _swap_one_value(path: Path) -> None:
    con = duckdb.connect(str(path))
    con.execute("UPDATE main.t SET text = 'forged' WHERE id = 1")
    con.execute("CHECKPOINT")
    con.close()


def test_pull_skips_the_read_database_and_a_swap_fails_its_name_hash(tmp_path: Path) -> None:
    b = _desk(tmp_path)
    url = _url(tmp_path)
    b.publish(url)
    remote_dir = tmp_path / "remote"
    db = remote_dir / "files" / _manifest(remote_dir)["read"]["file"]
    _swap_one_value(db)
    con = duckdb.connect(str(db), read_only=True)
    assert con.execute("SELECT count(*) FROM main.t").fetchone() == (3,)
    con.close()
    # A reader that uses the read database checks its bytes against its content name; the swap fails that check.
    assert hashlib.sha256(db.read_bytes()).hexdigest() != db.name.partition(".")[0]
    # laceleaf's own reader opens through the parts and never downloads the read database.
    with laceleaf.open(url, cache=tmp_path / "cache") as copy:
        assert copy.sql("SELECT count(*) FROM t").fetchone() == (3,)
    assert not any((tmp_path / "cache").rglob(db.name))
    b.close()


def test_a_publish_interrupted_after_the_read_database_keeps_the_previous_edition(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from laceleaf.sources import remote

    b = _desk(tmp_path)
    url = _url(tmp_path)
    first = b.publish(url)
    b.add_table("t", pa.table({"id": [4], "text": ["delta four"]}), key="id")
    real_put = remote.FileRemote.put
    sent: list[str] = []

    def failing_put(self: Any, key: str, data: Any) -> None:
        if key.startswith("manifests/"):
            raise OSError("connection reset")
        sent.append(key)
        real_put(self, key, data)

    monkeypatch.setattr(remote.FileRemote, "put", failing_put)
    with pytest.raises((OSError, laceleaf.LaceleafError)):
        b.publish(url)
    monkeypatch.undo()
    assert any(k.endswith(".duckdb") for k in sent)
    assert json.loads((tmp_path / "remote" / "latest").read_text())["manifest"] == first["edition"]
    with laceleaf.open(url, cache=tmp_path / "cache") as copy:
        assert copy.sql("SELECT count(*) FROM t").fetchone() == (3,)
        assert copy.sql("SELECT count(*) FROM pages_text").fetchone() == (6,)
    assert _plain(tmp_path / "remote")["relations"]["t"]["count"] == 3
    b.close()


def test_a_fresh_reader_opens_an_older_edition_by_its_id(tmp_path: Path) -> None:
    b = _desk(tmp_path)
    url = _url(tmp_path)
    a = b.publish(url)["edition"]
    a_ref = str(b.sql("SELECT cite FROM pages_text_evidence ORDER BY result_ref LIMIT 1").fetchone()[0])
    a_quote = b.read(a_ref).quote
    b.add_table("t", pa.table({"id": [4], "text": ["delta four"]}), key="id")
    b.add_files("files", [make_pdf(tmp_path / "new.pdf", ["Invoice 9 total 109"])])
    b.pages("files").run(page_text, into="pages_text")
    later = b.publish(url)["edition"]
    assert later != a and json.loads((tmp_path / "remote" / "latest").read_text())["manifest"] == later

    with laceleaf.open(url, edition=a, cache=tmp_path / "fresh") as old:
        assert old.pulled["edition"] == a
        assert old.sql("SELECT count(*) FROM t").fetchone() == (3,)
        assert old.sql("SELECT count(*) FROM pages_text").fetchone() == (6,)
        cite = old.read(a_ref)
        assert cite.quote == a_quote and "<img" in cite.show().markup
    with laceleaf.open(url, cache=tmp_path / "fresh") as new:
        assert new.pulled["edition"] == later and new.sql("SELECT count(*) FROM t").fetchone() == (4,)
    with pytest.raises(laceleaf.LaceleafError) as err:
        laceleaf.open(url, edition="0" * 64, cache=tmp_path / "fresh")
    assert err.value.code == "unknown_name"
    b.close()


def test_read_relations_match_the_exported_manifest_when_the_bucket_changes_mid_publish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    b = _desk(tmp_path)
    url = _url(tmp_path)
    real_names = laceleaf.Bucket.names

    def names_then_add(self: laceleaf.Bucket, kind: str | None = None) -> dict[str, str]:
        found = real_names(self, kind)
        if "late" not in found:
            self.add_table("late", pa.table({"id": [1], "text": ["added mid-publish"]}), key="id")
        return found

    monkeypatch.setattr(laceleaf.Bucket, "names", names_then_add)
    first = b.publish(url)
    monkeypatch.undo()
    published = _manifest(tmp_path / "remote")
    public = {n for n, e in published["relations"].items()
              if e["kind"] in ("table", "files", "layer", "view") and not e.get("recipe")}
    assert public <= set(published["read"]["relations"])
    # whatever the export holds, a retry of the same manifest reuses it, and it is complete
    if "late" not in published["relations"]:
        b.add_table("late", pa.table({"id": [1], "text": ["added mid-publish"]}), key="id")
    again = b.publish(url)
    final = _manifest(tmp_path / "remote")
    assert "late" in final["relations"] and "late" in final["read"]["relations"]
    assert _plain(tmp_path / "remote")["relations"]["late"]["count"] == 1
    assert again["edition"] != first["edition"] or "late" in published["read"]["relations"]
    b.close()


def test_a_recipe_published_before_its_first_refresh_declares_its_citation_columns(tmp_path: Path) -> None:
    b = laceleaf.open(tmp_path / "b", create=True)
    b.add_files("files", [make_pdf(tmp_path / "a.pdf", ["alpha beta"])])
    b.define("proofs", first_word, over=b.pages("files"))
    url = (tmp_path / "remote").as_uri()
    b.publish(url)
    assert _manifest(tmp_path / "remote")["read"]["relations"]["proofs"]["cite_columns"] == ["proof"]
    b.refresh("proofs")
    b.publish(url)
    assert _manifest(tmp_path / "remote")["read"]["relations"]["proofs"]["cite_columns"] == ["proof"]
    b.close()


def test_a_pinned_cold_open_counts_the_manifest_bytes(tmp_path: Path) -> None:
    b = laceleaf.open(tmp_path / "b", create=True)
    b.add_table("t", pa.table({"id": [1, 2], "text": ["one", "two"]}), key="id")
    url = (tmp_path / "remote").as_uri()
    edition = b.publish(url)["edition"]
    manifest = _manifest(tmp_path / "remote")
    manifest_bytes = (tmp_path / "remote" / "manifests" / f"{edition}.json").stat().st_size
    parts = sum((tmp_path / "remote" / "files" / name).stat().st_size for name in set(manifest["files"].values()))
    with laceleaf.open(url, edition=edition, cache=tmp_path / "cache") as copy:
        assert copy.pulled["bytes"] == parts + manifest_bytes
    with laceleaf.open(url, edition=edition, cache=tmp_path / "cache") as again:
        assert again.pulled["bytes"] == 0
    b.close()
