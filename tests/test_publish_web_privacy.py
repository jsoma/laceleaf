"""Track 1 tests: publish() local-path privacy, slim `<layer>_status` + attach binding,
static web flat Parquet + pre-resolved citations Parquet, and S3 ContentType/CacheControl headers.
"""
from __future__ import annotations

import hashlib
import io
import json
import sys
import types
import wave
from pathlib import Path
from typing import Any

import duckdb
import pyarrow.parquet as pq
import pytest
from conftest import make_pdf

import laceleaf
from laceleaf.sources import attach, remote
from laceleaf.storage.status_sql import stage_published_layer


@laceleaf.tool(columns={"text": str})
def _extract_page(page: Any) -> dict[str, Any]:
    txt = page.text()
    return {"text": txt, "cite": page.cite(txt)}


@laceleaf.tool(columns={"word": str, "proof": laceleaf.Citation})
def _first_word(page: Any) -> dict[str, Any]:
    word = page.text().split()[0]
    return {"word": word, "proof": page.cite(word)}


@laceleaf.tool(columns={"summary": str})
def _chain_summary(row: Any) -> dict[str, Any]:
    txt = str(row["text"])
    first = txt.split()[0]
    return {"summary": first, "cite": row.cite(first, field="text")}


def _manifest(remote_dir: Path) -> dict[str, Any]:
    latest = json.loads((remote_dir / "latest").read_text(encoding="utf-8"))
    return dict(json.loads((remote_dir / "manifests" / f"{latest['manifest']}.json").read_text(encoding="utf-8")))


def _make_wav(path: Path, seconds: float = 0.5) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    nframes = int(8000 * seconds)
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(b"\x00\x00" * nframes)
    path.write_bytes(buf.getvalue())
    return path


def _assert_zero_secret_in_edition(remote_dir: Path, secret: str) -> None:
    needle = secret.encode("utf-8")
    all_remote_files = [p for p in remote_dir.rglob("*") if p.is_file()]
    assert all_remote_files
    for fpath in all_remote_files:
        assert needle not in fpath.read_bytes(), f"raw bytes of {fpath.relative_to(remote_dir)} leaked {secret}"
        if fpath.suffix == ".parquet":
            tbl = pq.read_table(fpath)
            assert secret not in repr(tbl.to_pydict()), f"parquet contents of {fpath.name} leaked {secret}"
        elif fpath.suffix == ".duckdb":
            con = duckdb.connect(str(fpath), read_only=True)
            try:
                tables = con.execute(
                    "SELECT schema_name, table_name FROM duckdb_tables() WHERE NOT internal"
                ).fetchall()
                for sch, tname in tables:
                    rows = con.execute(f'SELECT * FROM "{sch}"."{tname}"').fetchall()
                    assert secret not in repr(rows), f"read.duckdb {sch}.{tname} leaked {secret}"
            finally:
                con.close()


# ---------------------------------------------------------------------------
# 1. Local-path PII privacy in publish()
# ---------------------------------------------------------------------------

def test_publish_leaks_zero_local_host_paths_across_all_edition_files(tmp_path: Path) -> None:
    secret = "SECRETUSERPATH"
    bucket_dir = tmp_path / f"{secret}_bucket"
    copy_dir = tmp_path / f"{secret}_manual_copy"
    link_dir = tmp_path / f"{secret}_manual_link"
    sync_dir = tmp_path / f"{secret}_synced"
    remote_dir = tmp_path / "published_remote"
    for d in (copy_dir, link_dir, sync_dir):
        d.mkdir(parents=True)

    pdf_copy = make_pdf(copy_dir / "alpha.pdf", ["Alpha invoice 100"])
    pdf_link = make_pdf(link_dir / "beta.pdf", ["Beta invoice 200"])
    (sync_dir / "gamma.txt").write_text("Gamma memo content", encoding="utf-8")

    with laceleaf.open(bucket_dir, create=True) as b:
        b.add_files("copied", [pdf_copy], root=copy_dir, copy=True)
        b.add_files("linked", [pdf_link], root=link_dir, copy=False)
        b.sync_folder("synced", sync_dir, copy=False)
        b.pages("copied").run(_extract_page, into="copied_pages")
        b.pages("linked").run(_extract_page, into="linked_pages")
        b.publish(remote_dir.as_uri())

        # Local bucket retains its own host metadata untouched.
        with b.core.catalog.read() as rev:
            assert secret in str(rev.relations["_files__copied"].meta.get("root", ""))
            assert secret in str(rev.relations["_files__linked"].meta.get("root", ""))
            assert secret in str(rev.relations["_files__synced"].meta.get("sync_root", ""))
        assert any(secret in str(r[0]) for r in b.sql("SELECT source_path FROM _files__copied").fetchall())

    _assert_zero_secret_in_edition(remote_dir, secret)

    manifest = _manifest(remote_dir)
    for rel_name in ("_files__copied", "_files__linked", "_files__synced"):
        meta = manifest["relations"][rel_name]["meta"]
        assert "root" not in meta and "sync_root" not in meta and "stat_cache" not in meta
        assert not any(k.startswith("source:") for k in meta)

    # Pulling works cleanly and preserves source_path schema as all-NULL.
    with laceleaf.open(remote_dir.as_uri(), cache=tmp_path / "pulled_cache", originals="all") as pulled:
        assert pulled.sql("SELECT file FROM copied").fetchall() == [("alpha.pdf",)]
        assert pulled.sql("SELECT file FROM linked").fetchall() == [("beta.pdf",)]
        assert pulled.sql("SELECT file FROM synced").fetchall() == [("gamma.txt",)]
        assert pulled.sql("SELECT source_path FROM _files__copied").fetchall() == [(None,)]
        assert pulled.sql("SELECT source_path FROM _files__linked").fetchall() == [(None,)]
        assert pulled.sql("SELECT count(*) FROM copied_pages").fetchone() == (1,)
        assert pulled.sql("SELECT count(*) FROM linked_pages").fetchone() == (1,)


def test_publish_sanitizes_status_parts_for_failed_tool_tracebacks_and_private_fields(tmp_path: Path) -> None:
    secret = "ZZPRIVFOLDERZZ"
    missing_path = tmp_path / secret / "missing_secret_input.txt"
    remote_dir = tmp_path / "published_remote"

    @laceleaf.tool(columns={"note": str})
    def _flaky_reader(row: Any, cfg_path: str = "") -> dict[str, Any]:
        if int(row["id"]) == 1:
            missing_path.read_text(encoding="utf-8")
        laceleaf.report_usage("private/internal-model", tokens_in=15, tokens_out=9, cost=0.125)
        return {"note": f"ok-{row['id']}"}

    with laceleaf.open(tmp_path / "bucket", create=True) as b:
        b.add_table("items", [{"id": 1}, {"id": 2}], key="id")
        run_out = b["items"].run(
            _flaky_reader(cfg_path=str(missing_path)),
            into="notes",
            strict=False,
        )
        assert run_out.summary.failed == 1 and run_out.summary.with_results == 1

        # Local bucket retains its own error message, settings, model, cost, and token counts.
        local_rows = b.sql(
            "SELECT state, code, message, settings, model, cost, tokens_in, tokens_out "
            "FROM _status__notes ORDER BY state"
        ).fetchall()
        by_state = {r[0]: r for r in local_rows}
        assert set(by_state) == {"done", "failed"}
        assert secret in str(by_state["failed"][2])
        assert secret in str(by_state["failed"][3])
        assert by_state["done"][4] == "private/internal-model"
        assert by_state["done"][5] == pytest.approx(0.125)
        assert (by_state["done"][6], by_state["done"][7]) == (15, 9)

        b.publish(remote_dir.as_uri())

    _assert_zero_secret_in_edition(remote_dir, secret)
    assert remote.READ_FORMAT >= 3

    # Pulled copy reopens cleanly, keeps done/failed status rows, and nulls all private status columns.
    with laceleaf.open(remote_dir.as_uri(), cache=tmp_path / "pulled_cache") as pulled:
        assert pulled.sql("SELECT note FROM notes").fetchall() == [("ok-2",)]
        pulled_status = pulled.sql(
            "SELECT state, code, message, settings, model, cost, tokens_in, tokens_out "
            "FROM notes_status ORDER BY state"
        ).fetchall()
        assert pulled_status == [
            ("done", None, None, None, None, None, None, None),
            ("failed", "tool_error", None, None, None, None, None, None),
        ]
        pulled_backing = pulled.sql(
            "SELECT message, settings, model, cost, tokens_in, tokens_out FROM _status__notes"
        ).fetchall()
        assert len(pulled_backing) == 2 and all(all(v is None for v in row) for row in pulled_backing)


# ---------------------------------------------------------------------------
# 2. Slim public `<layer>_status` in read.duckdb + attach() binding
# ---------------------------------------------------------------------------

def _publish_status_desk(tmp_path: Path) -> tuple[Path, str, set[str], dict[str, list[tuple[Any, ...]]]]:
    remote_dir = tmp_path / "desk_remote"
    remote_url = remote_dir.as_uri()
    pdf = make_pdf(tmp_path / "doc.pdf", ["Acme total 100", "Birch total 200"])
    backing_sigs: dict[str, list[tuple[Any, ...]]] = {}
    with laceleaf.open(tmp_path / "desk", create=True) as desk:
        desk.add_files("files", [pdf])
        desk.pages("files").run(_extract_page, into="direct_pages")
        desk.define("root_words", _first_word, over=desk.pages("files"))
        desk.refresh("root_words")
        desk.define("unrefreshed_words", _first_word, over=desk.pages("files"))
        p = desk.project("sub")
        p.define("proj_words", _first_word, over=desk.pages("files"))
        p.refresh("proj_words")
        with desk.core.catalog.read() as rev:
            for layer in ("root_words", "sub.proj_words"):
                made = stage_published_layer(rev.relations, layer)
                assert made is not None
                backing_sigs[f"{layer}_status"] = desk.sql(
                    f'SELECT input_unit_ref, fn, recipe_sig, run_sig, results_sig '
                    f'FROM main."_status__{made}" ORDER BY page'
                ).fetchall()
        desk.publish(remote_url)
        expected_names = set(desk.names())
    return remote_dir, remote_url, expected_names, backing_sigs


def _assert_recipe_status_sigs(
    remote_dir: Path,
    manifest: dict[str, Any],
    backing_sigs: dict[str, list[tuple[Any, ...]]],
    consumer: laceleaf.Bucket,
) -> None:
    con = duckdb.connect(str(remote_dir / "files" / manifest["read"]["file"]), read_only=True)
    try:
        for sname, expected in backing_sigs.items():
            assert len(expected) == 2 and all(all(v is not None for v in row) for row in expected)
            sch, _, tbl = manifest["read"]["status_relations"][sname]["stored"].partition(".")
            rd_rows = con.execute(
                f'SELECT unit_ref, fn, recipe_sig, run_sig, results_sig FROM "{sch}"."{tbl}" ORDER BY page'
            ).fetchall()
            assert rd_rows == expected, sname
            att_rows = consumer.sql(
                f'SELECT unit_ref, fn, recipe_sig, run_sig, results_sig FROM alice."{sname}" ORDER BY page'
            ).fetchall()
            assert att_rows == expected, sname
            pq_rows = sorted(
                pq.read_table(remote_dir / manifest["web"]["status_relations"][sname]).to_pylist(),
                key=lambda r: r["page"],
            )
            assert [(r["unit_ref"], r["fn"], r["recipe_sig"], r["run_sig"], r["results_sig"]) for r in pq_rows] == expected
    finally:
        con.close()


def test_publish_exports_slim_status_and_attach_binds_alias_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LACELEAF_REMOTE_CACHE", str(tmp_path / "rcache"))
    remote_dir, remote_url, expected_names, backing_sigs = _publish_status_desk(tmp_path)

    manifest = _manifest(remote_dir)
    read_sec = manifest["read"]
    assert set(read_sec["relations"]) == expected_names
    status_rels = read_sec["status_relations"]
    assert status_rels == {
        "direct_pages_status": {"stored": "main.direct_pages_status", "layer": "direct_pages"},
        "root_words_status": {"stored": "main.root_words_status", "layer": "root_words"},
        "sub.proj_words_status": {"stored": "sub.proj_words_status", "layer": "sub.proj_words"},
        "unrefreshed_words_status": {"stored": "main.unrefreshed_words_status", "layer": "unrefreshed_words"},
    }

    expected_cols = [
        "unit_ref", "state", "made_by", "fn", "recipe_sig", "run_sig",
        "using_sig", "results_sig", "ran_at", "file", "page",
    ]
    excluded_cols = {"message", "code", "settings", "cost", "tokens_in", "tokens_out", "model", "live", "seq", "last_attempt"}

    con = duckdb.connect(str(remote_dir / "files" / read_sec["file"]), read_only=True)
    try:
        for sname, info in status_rels.items():
            sch, _, tbl = info["stored"].partition(".")
            cols = [str(r[0]) for r in con.execute(f'DESCRIBE "{sch}"."{tbl}"').fetchall()]
            assert cols == expected_cols and not (set(cols) & excluded_cols), sname
        assert con.execute(
            'SELECT state, made_by, file, page FROM "main"."direct_pages_status" ORDER BY page'
        ).fetchall() == [("done", "_extract_page", "doc.pdf", 1), ("done", "_extract_page", "doc.pdf", 2)]
        assert con.execute(
            'SELECT state, made_by, file, page FROM "main"."root_words_status" ORDER BY page'
        ).fetchall() == [("done", "_first_word", "doc.pdf", 1), ("done", "_first_word", "doc.pdf", 2)]
        assert con.execute('SELECT count(*) FROM "main"."unrefreshed_words_status"').fetchone() == (0,)
    finally:
        con.close()

    consumer_path = tmp_path / "consumer"
    with laceleaf.open(consumer_path, create=True) as consumer:
        consumer.add_table("local_t", [{"id": 1}], key="id")
        consumer.attach("alice", remote_url)
        assert set(consumer.names()) == {"local_t"}
        assert attach.sql_name(consumer, "alice.direct_pages_status") is not None
        assert attach.view_name(consumer, "alice.direct_pages_status") == '"alice"."direct_pages_status"'
        _assert_recipe_status_sigs(remote_dir, manifest, backing_sigs, consumer)
        assert consumer.sql(
            "SELECT state, file, page FROM alice.direct_pages_status ORDER BY page"
        ).fetchall() == [("done", "doc.pdf", 1), ("done", "doc.pdf", 2)]
        consumer.save_view(
            "review_progress",
            "SELECT unit_ref, state, file, page FROM alice.direct_pages_status WHERE state = 'done'",
        )
        assert len(consumer["review_progress"].fetchall()) == 2

    with laceleaf.open(consumer_path) as reopened:
        assert len(reopened["review_progress"].fetchall()) == 2
        assert set(reopened.names()) == {"local_t", "review_progress"}


def test_out_of_date_recipe_stage_rows_export_null_signatures(tmp_path: Path) -> None:
    remote_dir = tmp_path / "stale_remote"
    pdf = make_pdf(tmp_path / "doc.pdf", ["Acme total 100"])
    with laceleaf.open(tmp_path / "desk", create=True) as desk:
        desk.add_files("files", [pdf])
        desk.define("words", _first_word, over=desk.pages("files"))
        desk.refresh("words")
        # Redefining the recipe without refreshing holds the prior layer as out_of_date.
        desk.define("words", _extract_page, over=desk.pages("files"))
        desk.publish(remote_dir.as_uri())

    manifest = _manifest(remote_dir)
    rows = pq.read_table(remote_dir / manifest["web"]["status_relations"]["words_status"]).to_pylist()
    assert len(rows) == 1 and rows[0]["state"] == "out_of_date"
    for col in ("fn", "recipe_sig", "run_sig", "using_sig", "results_sig"):
        assert rows[0][col] is None, col


# ---------------------------------------------------------------------------
# 3. Static web flat Parquet + pre-resolved citations Parquet
# ---------------------------------------------------------------------------

def test_publish_web_manifest_with_zero_citations(tmp_path: Path) -> None:
    no_cite_remote = tmp_path / "no_cite_remote"
    with laceleaf.open(tmp_path / "no_cite", create=True) as b0:
        b0.add_table("items", [{"id": 1, "name": "alpha"}], key="id")
        b0.add_table("empty_t", [], key="id", types={"id": int, "note": str})
        b0.publish(no_cite_remote.as_uri())

    m0 = _manifest(no_cite_remote)
    assert set(m0["web"]) == {"relations", "status_relations", "citations"}
    assert m0["web"]["citations"] is None
    assert m0["web"]["status_relations"] == {}
    assert set(m0["web"]["relations"]) == {"items", "empty_t"}
    for rel_path in m0["web"]["relations"].values():
        assert rel_path.startswith("files/") and rel_path.endswith(".parquet")
        fpath = no_cite_remote / rel_path
        assert fpath.is_file() and hashlib.sha256(fpath.read_bytes()).hexdigest() == fpath.stem
    assert pq.read_table(no_cite_remote / m0["web"]["relations"]["items"]).to_pydict()["name"] == ["alpha"]
    empty_tbl = pq.read_table(no_cite_remote / m0["web"]["relations"]["empty_t"])
    assert empty_tbl.num_rows == 0 and empty_tbl.column_names == ["unit_ref", "id", "note"]


def _build_rich_web_edition(tmp_path: Path) -> tuple[Path, dict[str, Any]]:
    rich_remote = tmp_path / "rich_remote"
    pdf = make_pdf(tmp_path / "invoice.pdf", ["Acme paid 500 dollars"])
    memo = tmp_path / "memo.txt"
    memo.write_text("Quarterly memo mentions Acme", encoding="utf-8")
    wav = _make_wav(tmp_path / "clip.wav", seconds=0.5)

    with laceleaf.open(tmp_path / "rich", create=True) as b:
        b.add_files("files", [pdf, memo, wav])
        b.pages("files").run(_extract_page, into="page_text")
        b.define("summaries", _chain_summary, over="page_text")
        b.refresh("summaries")

        pdf_ref = b.sql("SELECT unit_ref FROM files WHERE file = 'invoice.pdf'").fetchone()[0]
        memo_ref = b.sql("SELECT unit_ref FROM files WHERE file = 'memo.txt'").fetchone()[0]
        wav_ref = b.sql("SELECT unit_ref FROM files WHERE file = 'clip.wav'").fetchone()[0]
        c_box = b.cite(pdf_ref, page=1, bbox=(0.05, 0.05, 0.5, 0.25))
        c_txt = b.cite(memo_ref, "mentions Acme")
        c_wav = b.cite(wav_ref, t0=0.0, t1=0.25)
        b.add_table(
            "manual_cites",
            [
                {"id": 1, "kind": "box", "cite": c_box},
                {"id": 2, "kind": "txt", "cite": c_txt},
                {"id": 3, "kind": "wav", "cite": c_wav},
            ],
            key="id",
            types={"cite": laceleaf.Citation},
        )
        b.publish(rich_remote.as_uri())

        info = {
            "box": c_box.ref,
            "txt": c_txt.ref,
            "wav": c_wav.ref,
            "page": b.sql("SELECT cite[1] FROM page_text").fetchone()[0],
            "chain": b.sql("SELECT cite[1] FROM summaries").fetchone()[0],
            "pdf_blob": Path(str(b.sql("SELECT blob FROM files WHERE file = 'invoice.pdf'").fetchone()[0])).name,
            "memo_blob": Path(str(b.sql("SELECT blob FROM files WHERE file = 'memo.txt'").fetchone()[0])).name,
            "wav_blob": Path(str(b.sql("SELECT blob FROM files WHERE file = 'clip.wav'").fetchone()[0])).name,
        }
    return rich_remote, info


def test_publish_exports_web_flat_parquet_and_preresolved_citations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LACELEAF_REMOTE_CACHE", str(tmp_path / "rcache"))
    rich_remote, info = _build_rich_web_edition(tmp_path)

    web = _manifest(rich_remote)["web"]
    assert set(web["relations"]) == {"files", "page_text", "summaries", "manual_cites"}
    assert set(web["status_relations"]) == {"page_text_status", "summaries_status"}
    assert isinstance(web["citations"], str) and web["citations"].startswith("files/") and web["citations"].endswith(".parquet")

    st_tbl = pq.read_table(rich_remote / web["status_relations"]["page_text_status"])
    assert st_tbl.column_names == [
        "unit_ref", "state", "made_by", "fn", "recipe_sig", "run_sig",
        "using_sig", "results_sig", "ran_at", "file", "page",
    ]
    assert st_tbl.to_pydict()["state"] == ["done"]

    cites_path = rich_remote / web["citations"]
    assert hashlib.sha256(cites_path.read_bytes()).hexdigest() == cites_path.stem
    ctbl = pq.read_table(cites_path)
    assert ctbl.column_names == [
        "cite", "status", "grounding", "quote", "label", "file", "page",
        "blob", "time_start", "time_end", "highlights_json", "surface_json", "to_dict_json",
    ]
    by_cite = {row["cite"]: row for row in ctbl.to_pylist()}
    assert set(by_cite) == {info["box"], info["txt"], info["wav"], info["page"], info["chain"]}

    # PDF text-span citation.
    r_page = by_cite[info["page"]]
    assert r_page["status"] == "located" and r_page["file"] == "invoice.pdf" and r_page["page"] == 1
    assert r_page["blob"] == f"files/{info['pdf_blob']}" and (rich_remote / r_page["blob"]).is_file()
    highlights = json.loads(r_page["highlights_json"])
    assert len(highlights) >= 1 and all(0.0 <= h["x0"] <= h["x1"] <= 1.0 for h in highlights)
    surface = json.loads(r_page["surface_json"])
    assert surface["page"] == 1 and surface["blob"] == f"files/{info['pdf_blob']}"
    td_page = json.loads(r_page["to_dict_json"])
    assert td_page["ref"] == info["page"] and td_page["blob"] == f"files/{info['pdf_blob']}"
    assert td_page["highlights"] == highlights and td_page["surface"] == surface

    # Chained citation (summaries -> page_text -> invoice.pdf), bbox, text, and audio TimeRange.
    r_chain = by_cite[info["chain"]]
    assert r_chain["status"] == "located" and r_chain["file"] == "invoice.pdf" and r_chain["page"] == 1
    assert r_chain["blob"] == f"files/{info['pdf_blob']}" and len(json.loads(r_chain["highlights_json"])) >= 1
    assert by_cite[info["box"]]["blob"] == f"files/{info['pdf_blob']}" and len(json.loads(by_cite[info["box"]]["highlights_json"])) == 1
    assert by_cite[info["txt"]]["blob"] == f"files/{info['memo_blob']}" and by_cite[info["txt"]]["quote"] == "mentions Acme"
    assert by_cite[info["wav"]]["blob"] == f"files/{info['wav_blob']}"
    assert (by_cite[info["wav"]]["time_start"], by_cite[info["wav"]]["time_end"]) == (0.0, 0.25)

    # Overlay retain=True populates blob; retain=False sets blob=None for non-local upstream blobs.
    ov_retained, ov_linked = tmp_path / "ov_retained", tmp_path / "ov_linked"
    with laceleaf.open(tmp_path / "overlay", create=True) as ov:
        ov.attach("desk", rich_remote.as_uri())
        ov.save_view("carried", "SELECT cite FROM desk.manual_cites WHERE kind = 'box'", cite_columns=["cite"])
        ed_ref = ov.sql("SELECT cite FROM carried").fetchone()[0]
        ov.publish(ov_retained.as_uri(), retain=True)
        ov.publish(ov_linked.as_uri(), retain=False)

    ret_row = pq.read_table(ov_retained / _manifest(ov_retained)["web"]["citations"]).to_pylist()[0]
    assert ret_row["cite"] == ed_ref and ret_row["blob"] == f"files/{info['pdf_blob']}" and (ov_retained / ret_row["blob"]).is_file()
    lnk_row = pq.read_table(ov_linked / _manifest(ov_linked)["web"]["citations"]).to_pylist()[0]
    assert lnk_row["cite"] == ed_ref and lnk_row["blob"] is None


# ---------------------------------------------------------------------------
# 4. S3Remote.put ContentType and CacheControl headers
# ---------------------------------------------------------------------------

def test_s3_remote_put_sets_content_type_and_cache_control(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    put_calls: list[dict[str, Any]] = []
    upload_calls: list[dict[str, Any]] = []

    class FakeS3Client:
        def put_object(self, **kwargs: Any) -> None:
            put_calls.append(kwargs)

        def upload_file(self, filename: str, bucket: str, key: str, ExtraArgs: dict[str, Any] | None = None) -> None:
            upload_calls.append({"filename": filename, "bucket": bucket, "key": key, "ExtraArgs": ExtraArgs})

    fake_boto3 = types.ModuleType("boto3")
    fake_boto3.client = lambda service, endpoint_url=None: FakeS3Client()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "boto3", fake_boto3)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test-key")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test-secret")

    s3 = remote.S3Remote("my-bucket", "edition-prefix", None)

    s3.put("latest", b'{"version": 1}')
    s3.put("manifests/source-abc-v3.json", b'{"manifest": "deadbeef"}')
    s3.put("manifests/deadbeef.json", b'{"format": 2}')

    assert [(c["Key"], c["ContentType"], c["CacheControl"]) for c in put_calls] == [
        ("edition-prefix/latest", "application/json", "no-cache"),
        ("edition-prefix/manifests/source-abc-v3.json", "application/json", "no-cache"),
        ("edition-prefix/manifests/deadbeef.json", "application/json", "public, max-age=31536000, immutable"),
    ]

    dummy = tmp_path / "blob.bin"
    dummy.write_bytes(b"hello")
    cases = [
        ("files/aaa.parquet", "application/vnd.apache.parquet"),
        ("files/bbb.duckdb", "application/octet-stream"),
        ("files/ccc.pdf", "application/pdf"),
        ("files/txt.txt", "text/plain"),
        ("files/csv.csv", "text/csv"),
        ("files/tsv.tsv", "text/tab-separated-values"),
        ("files/ddd.mp4", "video/mp4"),
        ("files/vid.webm", "video/webm"),
        ("files/vid.mov", "video/quicktime"),
        ("files/vid.m4v", "video/x-m4v"),
        ("files/eee.mp3", "audio/mpeg"),
        ("files/fff.wav", "audio/wav"),
        ("files/aud.m4a", "audio/mp4"),
        ("files/aud.ogg", "audio/ogg"),
        ("files/aud.flac", "audio/flac"),
        ("files/aud.aac", "audio/aac"),
        ("files/ggg.webp", "image/webp"),
        ("files/hhh.png", "image/png"),
        ("files/iii.jpg", "image/jpeg"),
        ("files/jjj.jpeg", "image/jpeg"),
        ("files/img.gif", "image/gif"),
        ("files/img.avif", "image/avif"),
        ("files/kkk.json", "application/json"),
        # Active/scriptable and unknown types must never serve inline with script-capable MIME types.
        ("files/xss.html", "application/octet-stream"),
        ("files/xss.htm", "application/octet-stream"),
        ("files/xss.svg", "application/octet-stream"),
        ("files/xss.js", "application/octet-stream"),
        ("files/xss.mjs", "application/octet-stream"),
        ("files/xss.xhtml", "application/octet-stream"),
        ("files/xss.xml", "application/octet-stream"),
        ("files/xss.xsl", "application/octet-stream"),
        ("files/unknown.customext", "application/octet-stream"),
    ]
    for key, _ in cases:
        s3.put(key, dummy)

    assert [
        (c["key"], c["ExtraArgs"]["ContentType"], c["ExtraArgs"]["CacheControl"])
        for c in upload_calls
    ] == [
        (f"edition-prefix/{key}", mime, "public, max-age=31536000, immutable")
        for key, mime in cases
    ]
