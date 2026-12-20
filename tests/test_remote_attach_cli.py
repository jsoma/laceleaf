"""Tests for cli.py, remote.py, and attach.py."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import duckdb
import pyarrow as pa
import pytest
from conftest import make_pdf

import laceleaf
from laceleaf import cli
from laceleaf.core import bind as core_bind
from laceleaf.errors import LaceleafError
from laceleaf.media import blobs
from laceleaf.sources import attach, remote
from laceleaf.storage.sqlite import SQLiteCatalog


def _run_cli(capsys: pytest.CaptureFixture[str], argv: list[str]) -> tuple[int, str, str]:
    code = cli.main(argv)
    cap = capsys.readouterr()
    return code, cap.out, cap.err


def _remote_manifest(remote_dir: Path) -> dict[str, Any]:
    latest = json.loads((remote_dir / "latest").read_text(encoding="utf-8"))
    return dict(json.loads((remote_dir / "manifests" / f"{latest['manifest']}.json").read_text(encoding="utf-8")))


def _blobs_in(cache: Path) -> set[str]:
    bdir = cache / "blobs"
    return {p.name for p in bdir.rglob("*") if p.is_file() and not p.name.startswith(".")} if bdir.exists() else set()


# ---------------------------------------------------------------------------
# 1. CLI tests
# ---------------------------------------------------------------------------

def test_cli_init_status_table_files_sql_view_drop(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bpath = str(tmp_path / "work")
    code, out, err = _run_cli(capsys, ["init", bpath])
    assert code == 0 and err == "" and str((tmp_path / "work").resolve()) in out

    code, out, err = _run_cli(capsys, ["status", bpath])
    assert code == 0 and "(empty)" in out

    csv_file = tmp_path / "items.csv"
    csv_file.write_text("id,term\n1,Acme\n2,Beacon\n", encoding="utf-8")
    code, out, err = _run_cli(capsys, ["add-table", bpath, "items", str(csv_file), "--key", "id"])
    assert code == 0 and "2 added" in out

    csv_file.write_text("id,term\n1,Acme\n3,Cobalt\n", encoding="utf-8")
    code, out, err = _run_cli(capsys, ["add-table", bpath, "items", str(csv_file), "--key", "id", "--replace"])
    assert code == 0 and "1 added, 0 changed, 1 unchanged, 1 removed" in out

    txt = tmp_path / "note.txt"
    txt.write_text("Acme paid invoice 42", encoding="utf-8")
    code, out, err = _run_cli(capsys, ["add-files", bpath, "docs", str(txt)])
    assert code == 0

    code, out, err = _run_cli(capsys, ["save-view", bpath, "v_items", "SELECT id, term FROM items"])
    assert code == 0 and "saved view v_items" in out

    code, out, err = _run_cli(capsys, ["status", bpath])
    assert code == 0
    assert "items: 2 rows" in out
    assert "docs: 1 files" in out
    assert "views:\n  v_items" in out

    # sql: plain, --json, --csv, --param
    code, out, err = _run_cli(capsys, ["sql", bpath, "SELECT id, term FROM items WHERE id = $i", "--param", "i=3", "--json"])
    assert code == 0 and json.loads(out) == [{"id": 3, "term": "Cobalt"}]

    code, out, err = _run_cli(capsys, ["sql", bpath, "SELECT id, term FROM v_items ORDER BY id", "--csv"])
    assert code == 0 and list(csv.reader(io.StringIO(out))) == [["id", "term"], ["1", "Acme"], ["3", "Cobalt"]]

    # drop enforces dependency order
    code, out, err = _run_cli(capsys, ["drop", bpath, "items"])
    assert code == 1 and "v_items" in err

    code, out, err = _run_cli(capsys, ["drop", bpath, "v_items"])
    assert code == 0 and "dropped v_items" in out

    code, out, err = _run_cli(capsys, ["drop", bpath, "items"])
    assert code == 0 and "dropped items" in out


def test_cli_status_layer_and_duck_typed_plan_run_failures(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    bpath = tmp_path / "b"
    with laceleaf.open(bpath, create=True) as b:
        b.add_table("src", [{"id": "1", "txt": "hello"}], key="id")
        with b.core._read_rev() as rev:
            from laceleaf.core.engine import pin_inputs
            pin = pin_inputs(rev, sources=["src"])
            uref = b.sql("SELECT unit_ref FROM src").fetchone()[0]
        b.core.publish_derived("out_layer", [{"input_unit_ref": uref, "val": "ok"}], pin=pin, completed_source_refs=[uref])

    # Layer without <layer>_status descriptor renders cleanly in status
    code, out, err = _run_cli(capsys, ["status", str(bpath)])
    assert code == 0 and "layers:" in out and "out_layer: 1 results" in out

    # Duck-typed summary failures in _cmd_plan_or_run (no writer.Summary dependency)
    tool_file = tmp_path / "dummy_tool.py"
    tool_file.write_text("def dummy(x):\n    return None\n", encoding="utf-8")
    fake_summary = SimpleNamespace(
        failed=2,
        failures=[("src:1.0", "boom 1"), (None, "boom 2")],
        __str__=lambda self: "out_layer: 2 failed",
    )
    monkeypatch.setattr(laceleaf.Bucket, "run", lambda self, *a, **kw: SimpleNamespace(summary=fake_summary))
    code, out, err = _run_cli(capsys, ["run", str(bpath), f"{tool_file}:dummy", "--over", "src", "--into", "out_layer"])
    assert code == 1 and "failures:" in out and "out_layer src:1.0: boom 1" in out and "boom 2" in out


# ---------------------------------------------------------------------------
# 2. Remote publish + pull (manifest, read DB, lazy/all, snapshots, hygiene)
# ---------------------------------------------------------------------------

def test_publish_pull_lazy_all_snapshots_and_read_db(tmp_path: Path) -> None:
    remote_dir = tmp_path / "remote"
    url = remote_dir.as_uri()
    txt_file = tmp_path / "memo.txt"
    txt_file.write_text("Quarterly memo mentioning Acme", encoding="utf-8")
    pdf1 = make_pdf(tmp_path / "doc1.pdf", ["Invoice 1 total 100"])
    pdf2 = make_pdf(tmp_path / "doc2.pdf", ["Invoice 2 total 200"])

    with laceleaf.open(tmp_path / "src", create=True) as src:
        src.add_table("items", pa.table({"id": [1, 2], "name": ["Acme", "Birch"]}), key="id")
        src.add_files("files", [txt_file, pdf1, pdf2])
        src.save_view("acme_items", "SELECT id, name FROM items WHERE name = 'Acme'")
        txt_ref = src.sql("SELECT unit_ref FROM files WHERE file = 'memo.txt'").fetchone()[0]
        c_txt = src.cite(txt_ref, "Acme")
        src.add_table("findings", [{"id": 1, "note": "hit", "cite": c_txt}], key="id", types={"cite": laceleaf.Citation})

        first = src.publish(url)
        assert first["sent"] > 0 and first["skipped"] == 0 and first["bytes"] > 0
        # Deterministic republish sends 0
        again = src.publish(url)
        assert again["edition"] == first["edition"] and again["sent"] == 0

        m = _remote_manifest(remote_dir)
        assert m["format"] == 2 and m["version"] == first["revision"]
        assert set(m["read"]["relations"]) == set(src.names())
        assert m["read"]["relations"]["findings"]["cite_columns"] == ["cite"]
        assert m["read"]["relations"]["items"]["cite_columns"] == []
        for f in (remote_dir / "files").iterdir():
            assert hashlib.sha256(f.read_bytes()).hexdigest() == f.name.partition(".")[0]

        # Plain DuckDB reads read.duckdb without laceleaf
        rd = remote_dir / "files" / m["read"]["file"]
        con = duckdb.connect()
        try:
            con.execute(f"ATTACH '{rd}' AS rd (READ_ONLY)")
            assert con.execute("SELECT id, name FROM rd.main.items ORDER BY id").fetchall() == [(1, "Acme"), (2, "Birch")]
            assert con.execute("SELECT count(*) FROM rd.main.acme_items").fetchone() == (1,)
            assert con.execute("SELECT count(*) FROM rd.main.files").fetchone() == (3,)
        finally:
            con.close()

        # Pull lazy: fetches kind='text' blob (memo.txt), skips the 2 PDFs
        lazy_cache = tmp_path / "cache_lazy"
        with laceleaf.open(url, cache=lazy_cache, originals="lazy") as copy_lazy:
            assert copy_lazy.pulled["edition"] == first["edition"]
            assert copy_lazy.pulled["revision"] == first["revision"]
            assert copy_lazy.sql("SELECT id, name FROM items ORDER BY id").fetchall() == [(1, "Acme"), (2, "Birch")]
            assert copy_lazy.sql("SELECT count(*) FROM files").fetchone() == (3,)
            assert copy_lazy.read(c_txt.ref).quote == "Acme"
            lazy_blobs = _blobs_in(lazy_cache)
            assert len(lazy_blobs) == 1 and next(iter(lazy_blobs)).endswith(".txt")
            # Read-only enforcement
            with pytest.raises(LaceleafError) as ro_err:
                copy_lazy.add_table("x", [{"id": 1}], key="id")
            assert ro_err.value.code == "read_only"

        # Pull all: fetches all 3 blobs
        all_cache = tmp_path / "cache_all"
        with laceleaf.open(url, cache=all_cache, originals="all") as copy_all:
            assert len(_blobs_in(all_cache)) == 3

        # Publish v2, then open v1 by snapshot=edition and v2 as latest in shared cache
        src.add_table("items", pa.table({"id": [3], "name": ["Cobalt"]}), key="id")
        second = src.publish(url)
        assert second["edition"] != first["edition"]

        shared_cache = tmp_path / "shared"
        with laceleaf.open(url, edition=first["edition"], cache=shared_cache) as old, laceleaf.open(url, cache=shared_cache) as new:
            assert old.sql("SELECT count(*) FROM items").fetchone() == (2,)
            assert new.sql("SELECT count(*) FROM items").fetchone() == (3,)


def test_remote_corrupt_blob_and_foreign_dir_protection(tmp_path: Path) -> None:
    remote_dir = tmp_path / "remote"
    url = remote_dir.as_uri()
    pdf = make_pdf(tmp_path / "a.pdf", ["Alpha content"])
    with laceleaf.open(tmp_path / "src", create=True) as src:
        src.add_table("t", [{"id": 1, "v": "one"}], key="id")
        src.add_files("files", [pdf])
        ed = src.publish(url)["edition"]

    # Local bucket is NEVER overwritten when passed as cache=
    local_dir = tmp_path / "local_bucket"
    with laceleaf.open(local_dir, create=True) as local:
        local.add_table("t", [{"id": 1, "v": "local"}], key="id")
    before_files = sorted(p.name for p in local_dir.iterdir())
    with pytest.raises(LaceleafError) as foreign_err:
        laceleaf.open(url, cache=local_dir)
    assert foreign_err.value.code == "invalid_argument" and "cache=" in str(foreign_err.value)
    assert sorted(p.name for p in local_dir.iterdir()) == before_files
    with laceleaf.open(local_dir) as check_local:
        assert check_local.sql("SELECT v FROM t").fetchall() == [("local",)]

    # Corrupt blob aborts pull and leaves no snapshot or corrupt file
    bad_pdf = next((remote_dir / "files").glob("*.pdf"))
    bad_pdf.write_bytes(b"%PDF tampered")
    corrupt_cache = tmp_path / "corrupt_cache"
    with pytest.raises(LaceleafError) as err:
        laceleaf.open(url, cache=corrupt_cache, originals="all")
    assert err.value.code == "corrupt_blob" and bad_pdf.name in str(err.value)
    assert _blobs_in(corrupt_cache) == set()
    assert not any(s.name == ed for s in SQLiteCatalog(corrupt_cache).list_snapshots())

    # Cache belongs to one remote
    remote2 = tmp_path / "remote2"
    with laceleaf.open(tmp_path / "src2", create=True) as src2:
        src2.add_table("t", [{"id": 1, "v": "two"}], key="id")
        src2.publish(remote2.as_uri())
    owned_cache = tmp_path / "owned"
    with laceleaf.open(remote2.as_uri(), cache=owned_cache):
        pass
    with pytest.raises(LaceleafError) as claim_err:
        laceleaf.open(url, cache=owned_cache)
    assert claim_err.value.code == "invalid_argument" and "cache=" in str(claim_err.value)


# ---------------------------------------------------------------------------
# 3. Attach + bind_attached + is_valid_attached_cite + read_attached + retain
# ---------------------------------------------------------------------------

def test_attach_bind_validate_read_evidence_and_retain(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LACELEAF_REMOTE_CACHE", str(tmp_path / "rcache"))
    monkeypatch.delenv("AWS_ENDPOINT_URL", raising=False)
    monkeypatch.delenv("AWS_ENDPOINT_URL_S3", raising=False)
    desk_dir = tmp_path / "desk_remote"
    desk_url = "s3://test/desk"
    real_connect = remote.connect
    monkeypatch.setattr(
        remote,
        "connect",
        lambda u, endpoint_url=None: remote.FileRemote(desk_dir) if u == desk_url else real_connect(u, endpoint_url),
    )
    pdf_acme = make_pdf(tmp_path / "acme.pdf", ["Vendor Acme total 100"])
    pdf_delta = make_pdf(tmp_path / "delta.pdf", ["Vendor Delta total 400"])

    # Build and publish desk bucket with PDF page citations (scalar + list cite columns)
    with laceleaf.open(tmp_path / "desk", create=True) as desk:
        desk.add_files("files", [pdf_acme, pdf_delta])
        acme_ref = desk.sql("SELECT unit_ref FROM files WHERE file = 'acme.pdf'").fetchone()[0]
        delta_ref = desk.sql("SELECT unit_ref FROM files WHERE file = 'delta.pdf'").fetchone()[0]
        c_acme = desk.cite(acme_ref, "Acme total 100", page=1)
        c_delta = desk.cite(delta_ref, "Delta total 400", page=1)
        desk.add_table(
            "vendors",
            [
                {"id": 1, "vendor": "Acme", "amount": 100, "cite": c_acme, "cites": [c_acme]},
                {"id": 2, "vendor": "Delta", "amount": 400, "cite": c_delta, "cites": [c_delta]},
            ],
            key="id",
            types={"cite": laceleaf.Citation, "cites": list[laceleaf.Citation]},
        )
        ed1 = desk.publish(desk_url)["edition"]

    # Attach desk into beat bucket
    beat_path = tmp_path / "beat"
    with laceleaf.open(beat_path, create=True) as beat:
        beat.add_table("beat", [{"id": 1, "vendor": "Acme"}], key="id")
        beat.project("news")

        # Alias validation: reserved, invalid, collides with table or project
        for bad in ("main", "_laceleaf", "a.b", "", "x y"):
            with pytest.raises(LaceleafError) as e:
                beat.attach(bad, desk_url)
            assert e.value.code == "invalid_argument"
        for taken in ("beat", "BEAT", "news"):
            with pytest.raises(LaceleafError) as e:
                beat.attach(taken, desk_url)
            assert e.value.code == "name_collision"

        pinned = beat.attach("docs", desk_url)
        assert pinned == {"alias": "docs", "url": desk_url, "edition": ed1, "previous": None}
        assert attach.attachments(beat.core) == {"docs": {"url": desk_url, "endpoint": None, "edition": ed1}}

        # bind_attached wraps scalar VARCHAR and list VARCHAR[] cite columns with edition/<ed1>/
        with beat.core._read_rev() as rev:
            con = core_bind.bind_connection(beat.core, rev)
            try:
                attach.bind_attached(beat.core, con, rev)
                rows = con.execute("SELECT vendor, amount, cite, cites FROM docs.vendors ORDER BY vendor").fetchall()
                assert len(rows) == 2
                acme_cite_ref = rows[0][2]
                assert acme_cite_ref == f"edition/{ed1}/{c_acme.ref}"
                assert rows[0][3] == [acme_cite_ref]

                # Lane A compatibility helpers
                assert attach.split(beat.core, "docs.vendors", rev) == ("docs", "vendors")
                assert attach.pin(beat.core, "docs.vendors", rev) == ed1
                assert attach.view_name(beat.core, "docs.vendors", rev) == '"docs"."vendors"'
                assert attach.passed(beat.core, ["docs.vendors"], acme_cite_ref, con=con, rev=rev) is True
                assert attach.passed(beat.core, ["docs.vendors"], f"edition/{ed1}/fake", con=con, rev=rev) is False

                # Hook 2: is_valid_attached_cite
                assert attach.is_valid_attached_cite(beat.core, con, rev, acme_cite_ref) is True
                assert attach.is_valid_attached_cite(beat.core, con, rev, f"edition/{ed1}/forged#0-1") is False
                assert attach.is_valid_attached_cite(beat.core, con, rev, "edition/wrong/x") is False
            finally:
                con.close()

        # Store the attached citation in a beat table (using register_attached_edition until citations hook lands)
        beat.core.register_attached_edition(ed1, carried_refs={acme_cite_ref})
        beat.add_table("beat_hits", [{"id": 1, "vendor": "Acme", "cite": acme_cite_ref}], key="id", types={"cite": laceleaf.Citation})

        # Unregister manual stub so read_attached exercises real edition resolution (auto-fetches lazy PDF)!
        beat.core._attached_carried.clear()

        # Hook 3: read_attached + evidence
        got = attach.read_attached(beat.core, acme_cite_ref)
        assert got.ref == acme_cite_ref and got.quote == "Acme total 100" and got.page == 1
        assert beat.origin(acme_cite_ref) == {"cite": acme_cite_ref, "from": desk_url}
        pdf_blob_name = Path(str(got.path)).name

        # publish(retain=True) copies ONLY Acme's PDF (not Delta's!) and records locators
        kept_dir = tmp_path / "kept_remote"
        kept_url = kept_dir.as_uri()
        pub = beat.publish(kept_url, retain=True)
        assert pub["retained"] == 1
        km = _remote_manifest(kept_dir)
        assert km["retained"] == [pdf_blob_name]
        assert len(km["citation_locations"]) == 1 and km["citation_locations"][0]["cite"] == acme_cite_ref
        assert km["citation_locations"][0]["quote"] == "Acme total 100" and km["citation_locations"][0]["page"] == 1
        assert km["citation_locations"][0]["source_file"] == "acme.pdf"
        assert len(km["citation_locations"][0]["boxes"]) >= 1

    # Delete upstream desk_remote completely and switch to a cold remote cache!
    shutil.move(tmp_path / "desk_remote", tmp_path / "desk_gone")
    monkeypatch.setenv("LACELEAF_REMOTE_CACHE", str(tmp_path / "cold_rcache"))

    # Fresh reader opens kept_url: upstream is gone, yet read_attached / Located / evidence work from kept copy!
    with laceleaf.open(kept_url, cache=tmp_path / "reader_kept") as reader:
        loc_cite = attach.read_attached(reader.core, acme_cite_ref)
        assert isinstance(loc_cite, attach.Located)
        assert loc_cite.quote == "Acme total 100" and loc_cite.page == 1 and len(loc_cite.highlights()) >= 1
        assert loc_cite.file == "acme.pdf"
        assert loc_cite.page_image().stat().st_size > 0
        assert reader.origin(acme_cite_ref) == {"cite": acme_cite_ref, "from": kept_url}

        # bind_attached records unreachable error for docs alias, and explain() raises unreachable
        with reader.core._read_rev() as rev:
            con = core_bind.bind_connection(reader.core, rev)
            try:
                attach.bind_attached(reader.core, con, rev)
                with pytest.raises(LaceleafError) as ex:
                    attach.explain(reader.core, "SELECT * FROM docs.vendors")
                assert ex.value.code == "unreachable"
            finally:
                con.close()

    # Reopening beat persists the attachment in SQLiteCatalog; failed re-attach keeps previous pin
    with laceleaf.open(beat_path) as again:
        assert attach.attachments(again.core)["docs"]["edition"] == ed1
        with pytest.raises(LaceleafError) as unreach:
            again.attach("docs", desk_url)
        assert unreach.value.code == "unreachable" and ed1[:12] in str(unreach.value)
        assert attach.attachments(again.core)["docs"]["edition"] == ed1


def test_attach_mirror_repin_fallback_and_corrupt_read_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LACELEAF_REMOTE_CACHE", str(tmp_path / "rcache"))
    desk_dir = tmp_path / "desk_remote"
    desk_url = desk_dir.as_uri()
    pdf = make_pdf(tmp_path / "doc.pdf", ["Vendor Acme total 100"])
    with laceleaf.open(tmp_path / "desk", create=True) as desk:
        desk.add_files("files", [pdf])
        fref = desk.sql("SELECT unit_ref FROM files WHERE file = 'doc.pdf'").fetchone()[0]
        c = desk.cite(fref, "Acme total 100", page=1)
        desk.add_table("vendors", [{"id": 1, "vendor": "Acme", "cite": c}], key="id", types={"cite": laceleaf.Citation})
        ed1 = desk.publish(desk_url)["edition"]

    # Corrupt read DB is refused with corrupt_blob before recording attachment
    tampered_dir = tmp_path / "tampered"
    shutil.copytree(desk_dir, tampered_dir)
    rd = tampered_dir / "files" / _remote_manifest(tampered_dir)["read"]["file"]
    con = duckdb.connect(str(rd))
    con.execute("UPDATE main.vendors SET vendor = 'Forged'")
    con.execute("CHECKPOINT")
    con.close()
    with laceleaf.open(tmp_path / "victim", create=True) as victim:
        with pytest.raises(LaceleafError) as ce:
            victim.attach("docs", tampered_dir.as_uri())
        assert ce.value.code == "corrupt_blob"
        assert attach.attachments(victim.core) == {}

    # Mirror repin + liveness (gone on carrier delete)
    mirror_dir = tmp_path / "mirror"
    shutil.copytree(desk_dir, mirror_dir)
    mirror_url = mirror_dir.as_uri()
    with laceleaf.open(tmp_path / "beat", create=True) as beat:
        beat.attach("docs", desk_url)
        ref = f"edition/{ed1}/{c.ref}"
        beat.core.register_attached_edition(ed1, carried_refs={ref})
        beat.add_table("hits", [{"id": 1, "cite": ref}], key="id", types={"cite": laceleaf.Citation})
        beat.core._attached_carried.clear()

        # Delete PDF from desk_dir -> evidence returns from=None; repin to mirror_url -> evidence reads from mirror!
        for p in (desk_dir / "files").glob("*.pdf"):
            p.unlink()
        assert beat.origin(ref) == {"cite": ref, "from": None}
        moved = beat.attach("docs", mirror_url)
        assert moved["edition"] == ed1 and moved["previous"] == ed1
        assert beat.origin(ref) == {"cite": ref, "from": mirror_url}

        # Deleting carrier row makes read_attached raise gone
        beat.delete_rows("hits", 1)
        with pytest.raises(LaceleafError) as ge:
            attach.read_attached(beat.core, ref)
        assert ge.value.code == "gone"


def test_remote_s3_errors_and_interrupted_publish(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "boto3", None)
    with pytest.raises(LaceleafError) as dep_err:
        laceleaf.open("s3://some-bucket/desk", cache=tmp_path / "c1")
    assert dep_err.value.code == "missing_dependency" and "laceleaf[s3]" in str(dep_err.value)

    monkeypatch.setitem(sys.modules, "boto3", type(sys)("boto3"))
    monkeypatch.delenv("AWS_ACCESS_KEY_ID", raising=False)
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "x")
    with pytest.raises(LaceleafError) as cred_err:
        laceleaf.open("s3://some-bucket/desk", cache=tmp_path / "c2")
    assert cred_err.value.code == "missing_credentials" and "AWS_ACCESS_KEY_ID" in str(cred_err.value)
    monkeypatch.undo()

    url = (tmp_path / "rem").as_uri()
    with laceleaf.open(tmp_path / "src", create=True) as src:
        src.add_table("t", [{"id": 1, "v": "v1"}], key="id")
        first = src.publish(url)
        src.add_table("t", [{"id": 2, "v": "v2"}], key="id")
        real_put = remote.FileRemote.put

        def fail_manifest(self: Any, key: str, data: Any) -> None:
            if key.startswith("manifests/"):
                raise OSError("network dropped")
            real_put(self, key, data)

        monkeypatch.setattr(remote.FileRemote, "put", fail_manifest)
        with pytest.raises(OSError, match="network dropped"):
            src.publish(url)
        monkeypatch.undo()
        with laceleaf.open(url, cache=tmp_path / "reader") as copy:
            assert copy.pulled["edition"] == first["edition"]
            assert copy.sql("SELECT count(*) FROM t").fetchone() == (1,)


def test_publish_holds_pin_across_concurrent_drop_and_gc(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Blocker #1: publish() holds its reader pin through target.put/stat so concurrent drop+gc never deletes uploading parts."""
    bpath = tmp_path / "src"
    url = (tmp_path / "rem").as_uri()
    txt = tmp_path / "note.txt"
    txt.write_text("Acme contract 42", encoding="utf-8")

    with laceleaf.open(bpath, create=True) as src:
        src.add_table("items", [{"id": 1, "name": "Acme"}, {"id": 2, "name": "Beacon"}], key="id")
        src.add_files("docs", [txt])

        real_put = remote.FileRemote.put
        dropped = False

        def drop_and_gc_on_first_parquet(self: Any, key: str, data: Any) -> None:
            nonlocal dropped
            if not dropped and key.startswith("files/") and key.endswith(".parquet"):
                dropped = True
                with laceleaf.open(bpath) as writer:
                    writer.drop("items")
                    writer.drop("docs")
                    writer.gc()
            real_put(self, key, data)

        monkeypatch.setattr(remote.FileRemote, "put", drop_and_gc_on_first_parquet)
        pub = src.publish(url)
        monkeypatch.undo()
        assert dropped and pub["sent"] > 0

    with laceleaf.open(url, cache=tmp_path / "pulled") as copy:
        assert copy.sql("SELECT id, name FROM items ORDER BY id").fetchall() == [(1, "Acme"), (2, "Beacon")]
        assert copy.sql("SELECT file FROM docs").fetchall() == [("note.txt",)]


def test_publish_view_explicit_cite_columns(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Explicit save_view(..., cite_columns=...) controls published view provenance; undeclared views stay plain data (#7924, #7925)."""
    monkeypatch.setenv("LACELEAF_REMOTE_CACHE", str(tmp_path / "rcache"))
    desk_url = (tmp_path / "desk_remote").as_uri()
    memo = tmp_path / "memo.txt"
    memo.write_text("Acme paid invoice 77", encoding="utf-8")

    cte_sql = "WITH renamed(status, cite) AS (SELECT cite, status FROM claims) SELECT cite, status FROM renamed"
    with laceleaf.open(tmp_path / "desk", create=True) as desk:
        desk.add_files("files", [memo])
        fref = desk.sql("SELECT unit_ref FROM files WHERE file = 'memo.txt'").fetchone()[0]
        c_acme = desk.cite(fref, "Acme paid invoice 77")
        desk.add_table("notes", [{"id": 1, "status": "reviewed", "cite": "reviewed"}], key="id")
        desk.add_table("claims", [{"id": 1, "cite": c_acme, "status": "reviewed"}], key="id", types={"cite": laceleaf.Citation})

        # Validation: unknown column or non-VARCHAR column rejected.
        with pytest.raises(LaceleafError) as exc_bad_col:
            desk.save_view("bad_v", "SELECT id, cite FROM claims", cite_columns=["nope"])
        assert exc_bad_col.value.code == "invalid_argument"
        with pytest.raises(LaceleafError) as exc_bad_type:
            desk.save_view("bad_v2", "SELECT id, cite FROM claims", cite_columns=["id"])
        assert exc_bad_type.value.code == "invalid_argument"

        # Undeclared views publish with cite_columns=[] (zero guessed provenance).
        desk.save_view("review", "SELECT id, status AS cite FROM notes")
        desk.save_view("cte_undeclared", cte_sql)
        desk.save_view("union_swap", "SELECT cite, status FROM claims UNION ALL SELECT status, cite FROM claims")
        desk.save_view("star_dup", "SELECT notes.*, claims.* FROM notes CROSS JOIN claims")

        # Redeclaring identical SQL with cite_columns changes the descriptor (not skipped as a no-op).
        desk.save_view("cte_declared", cte_sql)
        rev_before = desk.catalog.head_revision()
        desk.save_view("cte_declared", cte_sql)
        assert desk.catalog.head_revision() == rev_before
        desk.save_view("cte_declared", cte_sql, cite_columns=["status"])
        assert desk.catalog.head_revision() == rev_before + 1
        # Repeating identical SQL + cite_columns is a true no-op.
        desk.save_view("cte_declared", cte_sql, cite_columns=["status"])
        assert desk.catalog.head_revision() == rev_before + 1

        # Explicit cite_columns on star_dup qualifies only the chosen disambiguated column.
        desk.save_view("star_declared", "SELECT notes.*, claims.* FROM notes CROSS JOIN claims", cite_columns=["cite_1"])
        # Declared views do not create or reserve <view>_evidence (#7939).
        with pytest.raises(LaceleafError) as exc_ev_missing:
            _ = desk["cte_declared_evidence"]
        assert exc_ev_missing.value.code == "unknown_name"
        ed = desk.publish(desk_url)["edition"]

        # Declaring a plain-text scalar or list column as cite_columns is refused at publish, leaving latest intact (#7939, #7940).
        desk.save_view("plain_bad_cite", "SELECT status FROM notes", cite_columns=["status"])
        with pytest.raises(LaceleafError) as exc_plain_pub:
            desk.publish(desk_url)
        assert exc_plain_pub.value.code == "citation_mismatch"
        assert "plain_bad_cite" in str(exc_plain_pub.value) and "status" in str(exc_plain_pub.value)
        assert json.loads((tmp_path / "desk_remote" / "latest").read_text())["manifest"] == ed
        desk.drop_view("plain_bad_cite")

        desk.save_view("plain_bad_list", "SELECT [status] AS bad_list FROM notes", cite_columns=["bad_list"])
        with pytest.raises(LaceleafError) as exc_list_pub:
            desk.publish(desk_url)
        assert exc_list_pub.value.code == "citation_mismatch"
        assert "plain_bad_list" in str(exc_list_pub.value) and "bad_list" in str(exc_list_pub.value)
        assert json.loads((tmp_path / "desk_remote" / "latest").read_text())["manifest"] == ed
        desk.drop_view("plain_bad_list")

    rels = _remote_manifest(tmp_path / "desk_remote")["read"]["relations"]
    assert rels["claims"]["cite_columns"] == ["cite"]
    assert rels["review"]["cite_columns"] == []
    assert rels["cte_undeclared"]["cite_columns"] == []
    assert rels["union_swap"]["cite_columns"] == []
    assert rels["star_dup"]["cite_columns"] == []
    assert rels["cte_declared"]["cite_columns"] == ["status"]
    assert rels["star_declared"]["cite_columns"] == ["cite_1"]

    with laceleaf.open(tmp_path / "beat", create=True) as beat:
        beat.attach("desk", desk_url)
        # Undeclared views keep raw strings untouched.
        assert beat.sql("SELECT cite FROM desk.review").fetchone() == ("reviewed",)
        assert beat.sql("SELECT cite, status FROM desk.cte_undeclared").fetchone() == ("reviewed", c_acme.ref)
        assert sorted(r[0] for r in beat.sql("SELECT cite FROM desk.union_swap").fetchall()) == sorted([c_acme.ref, "reviewed"])
        assert beat.sql("SELECT cite, cite_1 FROM desk.star_dup").fetchone() == ("reviewed", c_acme.ref)

        # Declared cite_columns qualify only the declared citation column and preserve plain text intact.
        expected_ed_ref = f"edition/{ed}/{c_acme.ref}"
        assert beat.sql("SELECT cite, status FROM desk.cte_declared").fetchone() == ("reviewed", expected_ed_ref)
        assert beat.sql("SELECT cite, cite_1 FROM desk.star_declared").fetchone() == ("reviewed", expected_ed_ref)

        # Adopted citation from declared view resolves cleanly via b.read().
        beat.add_table("adopted", [{"id": 1, "cite": expected_ed_ref}], key="id", types={"cite": laceleaf.Citation})
        got = beat.read(expected_ed_ref)
        assert got.ref == expected_ed_ref and got.quote == "Acme paid invoice 77"


def test_lane_c_7875_7880_end_to_end_integration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Combined 4.0b + Lane B2 + Lane C integration for #7875 B1/B4/B5/B6/B7 and #7880 quoted alias explain."""
    monkeypatch.setenv("LACELEAF_REMOTE_CACHE", str(tmp_path / "rcache"))
    desk_dir = tmp_path / "desk_remote"
    desk_url = desk_dir.as_uri()
    pdf = make_pdf(tmp_path / "memo.pdf", ["Vendor Acme paid 500"])

    # B1: open PDF box cite.show() renders <img>; closed bucket falls back to text-only & refuses page_image().
    src_path = tmp_path / "src"
    with laceleaf.open(src_path, create=True) as src:
        src.add_files("files", [pdf])
        fref = src.sql("SELECT unit_ref FROM files WHERE file = 'memo.pdf'").fetchone()[0]
        c_pdf = src.cite(fref, "Vendor Acme paid 500", page=1)
        c_box = src.cite(fref, page=1, bbox=(0.05, 0.05, 0.6, 0.3))
        html_open = c_box.show()._repr_html_()
        assert "<img" in html_open
        src.add_table("awards", [{"id": 1, "vendor": "Acme", "cite": c_pdf}], key="id", types={"cite": laceleaf.Citation})
        src.publish(desk_url)

    # After close, cite.show() must not crash or embed a newly rendered image, and page_image() raises closed.
    html_closed = c_box.show()._repr_html_()
    assert "<img" not in html_closed
    assert c_pdf.chain() == (c_pdf,)
    with pytest.raises(LaceleafError) as exc_closed:
        c_box.page_image()
    assert exc_closed.value.code == "closed"

    # B5 (alias collision), B6 (save_view over attach alias), B7 (forward attached Citation object).
    beat_path = tmp_path / "beat"
    with laceleaf.open(beat_path, create=True) as beat:
        beat.attach("source", desk_url)

        for colliding in ("source", "Source"):
            with pytest.raises(LaceleafError) as exc_tbl:
                beat.add_table(colliding, [{"id": 1}], key="id")
            assert exc_tbl.value.code == "name_collision"
            with pytest.raises(LaceleafError) as exc_proj:
                beat.project(colliding)
            assert exc_proj.value.code == "name_collision"

        beat.save_view("remote_awards", "SELECT id, vendor FROM source.awards")
        assert beat["remote_awards"].rows() == [{"id": 1, "vendor": "Acme"}]

        # B7: adopt edition ref into claims1, then forward the resulting Citation object into claims2.
        att_ref = beat.sql("SELECT cite FROM source.awards").fetchone()[0]
        assert isinstance(att_ref, str) and att_ref.startswith("edition/")
        beat.add_table("claims1", [{"id": 1, "cite": att_ref}], key="id", types={"cite": laceleaf.Citation})
        att_cite = beat["claims1"].rows()[0]["cite"]
        assert isinstance(att_cite, laceleaf.Citation) and att_cite.ref == att_ref
        beat.add_table("claims2", [{"id": 1, "cite": att_cite}], key="id", types={"cite": laceleaf.Citation})
        assert beat["claims2"].rows()[0]["cite"].ref == att_ref
        assert beat.read(att_cite).quote == "Vendor Acme paid 500"
        # N3: capture edition citation while open, then verify closing reading bucket refuses page_image() & show() drops <img>.
        ed_cite_for_close = beat.read(att_cite)
        assert "<img" in ed_cite_for_close.show()._repr_html_()

    assert "<img" not in ed_cite_for_close.show()._repr_html_()
    with pytest.raises(LaceleafError) as exc_ed_closed:
        ed_cite_for_close.page_image()
    assert exc_ed_closed.value.code == "closed"

    # Reopen beat: saved view over attached alias still works.
    with laceleaf.open(beat_path) as beat_reopen:
        assert beat_reopen["remote_awards"].rows() == [{"id": 1, "vendor": "Acme"}]

    # B4 + #7880 + N4: move remote offline, switch to cold cache, reopen -> local queries still work, while
    # source.awards, "source".awards, saved view over source.awards, and storing a carried ref raise unreachable.
    shutil.move(desk_dir, tmp_path / "desk_remote_offline")
    monkeypatch.setenv("LACELEAF_REMOTE_CACHE", str(tmp_path / "cold_cache"))
    with laceleaf.open(beat_path) as beat_offline:
        assert len(beat_offline["claims2"].rows(resolve_citations=False)) == 1
        for query in (
            "SELECT * FROM source.awards",
            'SELECT * FROM "source".awards',
            "SELECT * FROM remote_awards",
        ):
            with pytest.raises(LaceleafError) as exc_unreach:
                beat_offline.sql(query)
            assert exc_unreach.value.code == "unreachable"
        with pytest.raises(LaceleafError) as exc_n4:
            beat_offline.add_table("claims3", [{"id": 1, "cite": att_ref}], key="id", types={"cite": laceleaf.Citation})
        assert exc_n4.value.code == "unreachable"


def test_7922_n1_n2_file_location_page_refs_and_bbox_record_parity(tmp_path: Path) -> None:
    """Claude #7922 N1 & N2: File.cite(location=TextSpan|Box, page=N) preserves page in ref, and bbox= vs location=Box match."""
    from laceleaf.units import Box, File, TextSpan

    pdf = make_pdf(tmp_path / "two_page.pdf", ["Total page one", "Total page two"])
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_files("docs", [pdf])
        rec = b.sql("SELECT unit_ref, file, blob, page_count, kind FROM docs").rows()[0]
        f = File.__new__(File)
        f.ref, f._run, f._using, f._prior, f._using_sig = rec["unit_ref"], None, (), (), ()
        f.file, f.path, f.page_count, f.duration, f.added_at, f.error, f.kind, f.mime = (
            rec["file"], str(b.path / "blobs" / rec["blob"]), rec["page_count"], None, None, None, rec["kind"], "application/pdf",
        )

        # N1: TextSpan and Box with page=1 vs page=2 yield 4 distinct refs matching b.cite().
        bb = (0.05, 0.05, 0.5, 0.25)
        ft1 = f.cite("Total", location=TextSpan(0, 5, page=1))
        ft2 = f.cite("Total", location=TextSpan(0, 5, page=2))
        fb1 = f.cite(location=Box(*bb, page=1))
        fb2 = f.cite(location=Box(*bb, page=2))
        assert len({ft1.ref, ft2.ref, fb1.ref, fb2.ref}) == 4
        assert ft1.ref == b.cite(rec["unit_ref"], "Total", page=1).ref
        assert ft2.ref == b.cite(rec["unit_ref"], "Total", page=2).ref
        assert fb1.ref == b.cite(rec["unit_ref"], bbox=bb, page=1).ref
        assert fb2.ref == b.cite(rec["unit_ref"], bbox=bb, page=2).ref

        # N2: bbox= and location=Box produce identical refs AND identical registry records (width/height filled).
        c_bbox = b.cite(rec["unit_ref"], bbox=bb, page=1)
        c_loc = b.cite(rec["unit_ref"], location=Box(*bb, page=1))
        p_bbox = f.page(1).cite(bbox=bb)
        p_loc = f.page(1).cite(location=Box(*bb))
        assert c_bbox.ref == c_loc.ref == p_bbox.ref == p_loc.ref == fb1.ref
        assert isinstance(c_bbox.location, Box) and isinstance(c_loc.location, Box) and isinstance(p_loc.location, Box)
        assert c_bbox.location.width == c_loc.location.width == p_loc.location.width == fb1.location.width
        assert c_bbox.location.height == c_loc.location.height == p_loc.location.height == fb1.location.height
        assert c_bbox.location.width is not None and c_bbox.location.height is not None

        # Storing both bbox= and location=Box must not raise registry conflict, and File/Page records match identically.
        from laceleaf.citations import _citation_to_record

        assert _citation_to_record(c_bbox) == _citation_to_record(c_loc) == _citation_to_record(p_loc) == _citation_to_record(fb1)
        b.add_table("boxes", [{"id": 1, "cite": c_bbox}], key="id", types={"cite": laceleaf.Citation})
        b.add_table("boxes", [{"id": 2, "cite": c_loc}], key="id", types={"cite": laceleaf.Citation})
        assert len(b["boxes"].rows()) == 2


def test_7931_dependent_view_cite_validation_and_retained_view_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Codex #7931: redefining an upstream view cannot invalidate dependent cite_columns; publish(retain=True) retains declared view refs."""
    monkeypatch.setenv("LACELEAF_REMOTE_CACHE", str(tmp_path / "rcache"))

    # 1. Upstream view redefinition that changes type or renames/drops a dependent view's declared cite_column is refused atomically.
    with laceleaf.open(tmp_path / "dep_check", create=True) as b:
        b.save_view("source_view", "SELECT 'unit:test:1.0' AS proof, 'ok' AS tag")
        b.save_view("report", "SELECT * FROM source_view", cite_columns=["proof"])
        head = b.catalog.head_revision()
        for invalid_sql in (
            "SELECT 42 AS proof, 'ok' AS tag",
            "SELECT 'unit:test:1.0' AS renamed_proof, 'ok' AS tag",
            "SELECT 'ok' AS tag",
        ):
            with pytest.raises(LaceleafError) as exc_dep:
                b.save_view("source_view", invalid_sql)
            assert exc_dep.value.code == "invalid_argument"
            assert b.catalog.head_revision() == head
        # Compatible redefinition (still VARCHAR proof) succeeds.
        b.save_view("source_view", "SELECT 'unit:test:2.0' AS proof, 'ok2' AS tag")
        assert b.catalog.head_revision() == head + 1

        # Shadowing a base table with a non-VARCHAR proof column also refuses atomically (#7936).
        b.add_table("base_src", [{"id": 1, "proof": "unit:test:1.0"}], key="id")
        b.project("desk")
        b.save_view("desk.v", "SELECT id, proof FROM base_src", cite_columns=["proof"])
        head_shadow = b.catalog.head_revision()
        with pytest.raises(LaceleafError) as exc_shadow:
            b.add_table("desk.base_src", [{"id": 1, "proof": 42}], key="id")
        assert exc_shadow.value.code == "invalid_argument"
        assert b.catalog.head_revision() == head_shadow
        b.add_table("desk.base_src", [{"id": 1, "proof": "unit:test:2.0"}], key="id")
        assert b.catalog.head_revision() == head_shadow + 1

    # 2. Overlay whose ONLY carried refs live in declared scalar + list columns of a saved view over upstream.notes.
    src_dir = tmp_path / "source_pub"
    overlay_dir = tmp_path / "overlay_pub"
    with laceleaf.open(tmp_path / "source", create=True) as src:
        memo = tmp_path / "memo.txt"
        memo.write_text("original evidence body", encoding="utf-8")
        src.add_files("docs", [memo])
        fref = src.sql("SELECT unit_ref FROM docs").fetchone()[0]
        c1 = src.cite(fref, "original evidence")
        c2 = src.cite(fref, "evidence body")
        src.add_table(
            "notes",
            [{"id": 1, "cite": c1, "more_cites": [c2]}],
            key="id",
            types={"cite": laceleaf.Citation, "more_cites": list[laceleaf.Citation]},
        )
        src.publish(src_dir.as_uri())

    with laceleaf.open(tmp_path / "overlay", create=True) as ov:
        ov.attach("upstream", src_dir.as_uri())
        ov.save_view(
            "evidence",
            "SELECT cite AS proof, more_cites AS proof_list FROM upstream.notes",
            cite_columns=["proof", "proof_list"],
        )
        ref1, ref_list = ov.sql("SELECT proof, proof_list FROM evidence").fetchone()
        ref2 = ref_list[0]
        ed = ov.publish(overlay_dir.as_uri(), retain=True)["edition"]
        manifest = _remote_manifest(overlay_dir)
        loc_cites = {loc["cite"] for loc in manifest["citation_locations"]}
        assert ref1 in loc_cites and ref2 in loc_cites

    # Move original source offline + cold cache: fresh recipient resolves BOTH retained proofs cleanly!
    shutil.move(src_dir, tmp_path / "source_pub_offline")
    monkeypatch.setenv("LACELEAF_REMOTE_CACHE", str(tmp_path / "cold_rcache"))
    with laceleaf.open(overlay_dir.as_uri(), cache=tmp_path / "recipient_cache") as recipient:
        got1 = recipient.read(ref1)
        got2 = recipient.read(ref2)
        assert got1.quote == "original evidence"
        assert got2.quote == "evidence body"
        assert got1.file == "memo.txt"
        assert got2.file == "memo.txt"



