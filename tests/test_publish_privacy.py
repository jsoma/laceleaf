"""Privacy regression tests: publish() drops local file:// attachment URLs everywhere."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from conftest import make_pdf

import laceleaf
from laceleaf.sources import attach, remote
from laceleaf.storage.catalog import RelationDescriptor


@laceleaf.tool(columns={"vendor": str, "amount": int})
def _vendor_line(page: Any) -> dict[str, Any] | None:
    words = page.text().split()
    if len(words) < 4 or words[0] != "Vendor":
        return None
    return {"vendor": words[1], "amount": int(words[3]), "cite": page.cite(f"{words[1]} total {words[3]}")}


@laceleaf.tool(columns={"amount": int})
def _match_vendor(row: Any) -> dict[str, Any] | None:
    hits = row.reference["docs.vendors"].project("amount, cite").fetchall()
    if not hits:
        return None
    amount, cite = hits[0]
    return {"amount": amount, "cite": cite}


def _manifest(remote_dir: Path) -> dict[str, Any]:
    latest = json.loads((remote_dir / "latest").read_text(encoding="utf-8"))
    return dict(json.loads((remote_dir / "manifests" / f"{latest['manifest']}.json").read_text(encoding="utf-8")))


def _assert_zero_tokens_in_edition(remote_dir: Path, *tokens: str) -> None:
    all_files = [p for p in remote_dir.rglob("*") if p.is_file()]
    assert all_files
    for fpath in all_files:
        raw = fpath.read_bytes()
        for tok in tokens:
            assert tok.encode("utf-8") not in raw, f"raw bytes of {fpath.relative_to(remote_dir)} leaked {tok!r}"
        if fpath.suffix == ".parquet":
            text_repr = repr(pq.read_table(fpath).to_pydict())
            for tok in tokens:
                assert tok not in text_repr, f"parquet {fpath.name} leaked {tok!r}"
        elif fpath.suffix == ".duckdb":
            con = duckdb.connect(str(fpath), read_only=True)
            try:
                tables = con.execute(
                    "SELECT schema_name, table_name FROM duckdb_tables() WHERE NOT internal"
                ).fetchall()
                for sch, tname in tables:
                    rows = con.execute(f'SELECT * FROM "{sch}"."{tname}"').fetchall()
                    rows_repr = repr(rows)
                    for tok in tokens:
                        assert tok not in rows_repr, f"read.duckdb {sch}.{tname} leaked {tok!r}"
            finally:
                con.close()


def _publish_desk(dest_dir: Path, work_dir: Path) -> str:
    work_dir.mkdir(parents=True, exist_ok=True)
    pdf = make_pdf(work_dir / "acme.pdf", ["Vendor Acme total 100"])
    with laceleaf.open(work_dir / "desk_bucket", create=True) as desk:
        desk.add_files("files", [pdf])
        desk.define("vendors", _vendor_line, over=desk.pages("files"))
        desk.refresh()
        return str(desk.publish(dest_dir.as_uri())["edition"])


def _assert_retained_reader(kept_dir: Path, kept_url: str, cite_ref: str, cache_dir: Path) -> None:
    with laceleaf.open(kept_url, cache=cache_dir) as reader:
        assert reader.store.manifest["attachments"] == {}
        got = reader.read(cite_ref)
        assert got.quote == "Acme total 100" and got.page == 1 and len(got.highlights()) == 1
        assert "<img" in got.show().markup and got.page_image().stat().st_size > 0
        assert reader.origin(cite_ref) == {"cite": cite_ref, "from": kept_url}
        assert reader.sql("SELECT amount FROM beat_hits").fetchall() == [(100,)]
        with pytest.raises(laceleaf.LaceleafError) as view_err:
            reader.sql("SELECT * FROM carried_view")
        assert view_err.value.code == "unreachable"

    web_cites = pq.read_table(kept_dir / _manifest(kept_dir)["web"]["citations"]).to_pylist()
    by_cite = {row["cite"]: row for row in web_cites}
    assert cite_ref in by_cite
    assert by_cite[cite_ref]["status"] == "located" and by_cite[cite_ref]["quote"] == "Acme total 100"
    assert isinstance(by_cite[cite_ref]["blob"], str) and (kept_dir / by_cite[cite_ref]["blob"]).is_file()


def _assert_linked_reader(linked_url: str, cite_ref: str, cache_dir: Path) -> None:
    with laceleaf.open(linked_url, cache=cache_dir) as reader:
        assert reader.store.manifest["attachments"] == {}
        assert reader.sql("SELECT amount FROM beat_hits").fetchall() == [(100,)]
        with pytest.raises(laceleaf.LaceleafError) as cite_err:
            reader.read(cite_ref)
        assert cite_err.value.code == "unreachable"
        assert reader.origin(cite_ref) == {"cite": cite_ref, "from": None}
        with pytest.raises(laceleaf.LaceleafError):
            reader.sql("SELECT count(*) FROM docs.vendors")
        with pytest.raises(laceleaf.LaceleafError) as view_err:
            reader.sql("SELECT * FROM carried_view")
        assert view_err.value.code == "unreachable"


def test_publish_drops_local_file_attachments_for_both_retain_modes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LACELEAF_REMOTE_CACHE", str(tmp_path / "cache"))
    secret = "ZZATTACHSECRETZZ"
    secret_remote_dir = tmp_path / secret / "desk_remote"
    desk_url = secret_remote_dir.as_uri()
    _publish_desk(secret_remote_dir, tmp_path / "desk_src")

    kept_dir, linked_dir = tmp_path / "published_kept", tmp_path / "published_linked"
    kept_url, linked_url = kept_dir.as_uri(), linked_dir.as_uri()

    with laceleaf.open(tmp_path / "overlay", create=True) as b:
        b.add_table("beat", pa.table({"id": [1], "vendor": ["Acme"]}), key="id")
        b.attach("docs", desk_url)
        b.define("beat_hits", _match_vendor, over="beat", reference={"docs.vendors": "vendor"})
        b.refresh()
        b.save_view("carried_view", "SELECT vendor, cite FROM docs.vendors", cite_columns=["cite"])
        cite_ref = str(b.sql("SELECT cite[1] FROM beat_hits").fetchone()[0])

        assert b.publish(kept_url, retain=True)["retained"] == 1
        assert "retained" not in b.publish(linked_url, retain=False)
        assert b.store.manifest["attachments"]["docs"]["url"] == desk_url

    for pub_dir in (kept_dir, linked_dir):
        _assert_zero_tokens_in_edition(pub_dir, secret, "file://")
        manifest = _manifest(pub_dir)
        assert manifest["attachments"] == {}
        assert manifest["relations"][attach.ATTACHMENTS_REGISTRY_NAME]["meta"]["attachments"] == {}

    monkeypatch.setenv("LACELEAF_REMOTE_CACHE", str(tmp_path / "cold_cache"))
    _assert_retained_reader(kept_dir, kept_url, cite_ref, tmp_path / "reader_kept")
    _assert_linked_reader(linked_url, cite_ref, tmp_path / "reader_linked")


def test_local_attachment_url_helper_and_mixed_remote_preservation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Direct unit checks on _is_local_attachment_url.
    for local_url in (
        "file:///tmp/secret/edition",
        "FILE:///tmp/secret/edition",
        "file://localhost/tmp/secret/edition",
        "file:/tmp/secret/edition",
        "/tmp/secret/edition",
        "relative/path/edition",
        "",
        "   ",
        None,
        123,
    ):
        assert remote._is_local_attachment_url(local_url) is True, local_url

    for remote_url in (
        "s3://newsroom-bucket/editions/desk",
        "https://editions.example.org/desk",
        "http://127.0.0.1:8080/desk",
        "S3://BUCKET/prefix",
        "HTTPS://EDITIONS.EXAMPLE.ORG/desk",
    ):
        assert remote._is_local_attachment_url(remote_url) is False, remote_url

    # End-to-end publish() with mixed local file:// + remote s3://, https://, http:// attachments.
    monkeypatch.setenv("LACELEAF_REMOTE_CACHE", str(tmp_path / "cache"))
    monkeypatch.delenv("AWS_ENDPOINT_URL", raising=False)
    monkeypatch.delenv("AWS_ENDPOINT_URL_S3", raising=False)

    secret = "ZZATTACHSECRETZZ"
    local_remote_dir = tmp_path / secret / "local_desk"
    s3_backing_dir = tmp_path / "s3_backing"
    ed_local = _publish_desk(local_remote_dir, tmp_path / "src_local")
    ed_s3 = _publish_desk(s3_backing_dir, tmp_path / "src_s3")

    s3_url = "s3://newsroom/desk"
    real_connect = remote.connect
    monkeypatch.setattr(
        remote,
        "connect",
        lambda u, endpoint_url=None: remote.FileRemote(s3_backing_dir) if u == s3_url else real_connect(u, endpoint_url),
    )

    pub_dir = tmp_path / "published_mixed"
    with laceleaf.open(tmp_path / "mixed_bucket", create=True) as b:
        b.add_table("items", [{"id": 1}], key="id")
        b.attach("local_docs", local_remote_dir.as_uri())
        b.attach("s3_docs", s3_url)
        # Also record https://, http://, and bare-path entries in _laceleaf_attachments to verify filtering.
        with b.core.catalog.write() as tx:
            cur = attach.attachments(b.core, tx)
            merged = {
                **cur,
                "https_docs": {"url": "https://cdn.example.org/editions/main", "endpoint": None, "edition": ed_s3},
                "http_docs": {"url": "http://internal.example.org:8080/editions/dev", "endpoint": None, "edition": ed_s3},
                "bare_docs": {"url": f"/var/private/{secret}/desk", "endpoint": None, "edition": ed_local},
            }
            tx.set_relation(
                RelationDescriptor(
                    name=attach.ATTACHMENTS_REGISTRY_NAME,
                    schema=(),
                    policy="keyed",
                    parts=(),
                    keys=(),
                    meta={"internal": True, "attachments": merged},
                )
            )
        b.publish(pub_dir.as_uri())

    _assert_zero_tokens_in_edition(pub_dir, secret, "file://")
    manifest = _manifest(pub_dir)
    expected_kept = {
        "s3_docs": {"url": s3_url, "endpoint": None, "edition": ed_s3},
        "https_docs": {"url": "https://cdn.example.org/editions/main", "endpoint": None, "edition": ed_s3},
        "http_docs": {"url": "http://internal.example.org:8080/editions/dev", "endpoint": None, "edition": ed_s3},
    }
    assert manifest["attachments"] == expected_kept
    assert manifest["relations"][attach.ATTACHMENTS_REGISTRY_NAME]["meta"]["attachments"] == expected_kept


def test_republish_over_legacy_v3_source_index_rebuilds_clean_v4_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert remote.READ_FORMAT >= 4
    monkeypatch.setenv("LACELEAF_REMOTE_CACHE", str(tmp_path / "cache"))
    secret = "ZZATTACHSECRETZZ"
    secret_remote_dir = tmp_path / secret / "desk_remote"
    desk_url = secret_remote_dir.as_uri()
    _publish_desk(secret_remote_dir, tmp_path / "desk_src")

    pub_dir = tmp_path / "republish_target"
    with laceleaf.open(tmp_path / "bucket", create=True) as b:
        b.add_table("items", [{"id": 1}], key="id")
        b.attach("docs", desk_url)

        # Simulate an older v3 publish that cached a manifest containing the file:// attachment URL.
        with b.core._read_rev() as rev:
            legacy_base = {
                **remote.export_static_manifest(rev),
                "version": rev.revision,
                "attachments": attach.attachments(b.core, rev),
            }
            legacy_source = hashlib.sha256(json.dumps(legacy_base, sort_keys=True).encode()).hexdigest()
        legacy_body = json.dumps({**legacy_base, "files": {}, "read": {"relations": {}, "file": "x.duckdb"}}, sort_keys=True).encode()
        legacy_digest = hashlib.sha256(legacy_body).hexdigest()
        (pub_dir / "manifests").mkdir(parents=True)
        (pub_dir / "manifests" / f"{legacy_digest}.json").write_bytes(legacy_body)
        (pub_dir / "manifests" / f"source-{legacy_source}-v3.json").write_text(
            json.dumps({"manifest": legacy_digest}), encoding="utf-8",
        )
        (pub_dir / "latest").write_text(
            json.dumps({"version": 1, "manifest": legacy_digest}), encoding="utf-8",
        )

        # Republishing the unchanged bucket MUST build a fresh v4 edition rather than reusing v3.
        result = b.publish(pub_dir.as_uri())
        assert result["edition"] != legacy_digest
        assert result["sent"] > 0

        # A subsequent republish of the same unchanged bucket reuses the clean v4 source index.
        again = b.publish(pub_dir.as_uri())
        assert again["edition"] == result["edition"]
        assert again["sent"] == 0

    latest = json.loads((pub_dir / "latest").read_text(encoding="utf-8"))
    assert latest["manifest"] == result["edition"]
    v4_indexes = list((pub_dir / "manifests").glob(f"source-*-v{remote.READ_FORMAT}.json"))
    assert len(v4_indexes) == 1
    assert json.loads(v4_indexes[0].read_text(encoding="utf-8"))["manifest"] == result["edition"]

    new_manifest_bytes = (pub_dir / "manifests" / f"{result['edition']}.json").read_bytes()
    assert secret.encode("utf-8") not in new_manifest_bytes
    assert b"file://" not in new_manifest_bytes
    new_manifest = json.loads(new_manifest_bytes)
    assert new_manifest["attachments"] == {}
    assert new_manifest["relations"][attach.ATTACHMENTS_REGISTRY_NAME]["meta"]["attachments"] == {}
