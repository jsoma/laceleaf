"""Publish a bucket to a remote prefix and open a read-only copy of it. Every test runs over file://."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import pyarrow as pa
import pytest
from conftest import make_pdf

import laceleaf


@laceleaf.tool(columns={"text": str})
def page_text(page: Any) -> dict[str, Any]:
    text = page.text()
    return {"text": text, "cite": page.cite(text)}


def _desk(tmp_path: Path) -> laceleaf.Bucket:
    b = laceleaf.open(tmp_path / "desk", create=True)
    b.add_table("t", pa.table({"id": [1, 2, 3], "text": ["alpha one", "beta two", "gamma three"]}), key="id")
    pdfs = [make_pdf(tmp_path / f"doc{i}.pdf", [f"Invoice {i} total 10{i}", f"Page two of {i}"]) for i in range(3)]
    b.add_files("files", pdfs)
    b.pages("files").run(page_text, into="pages_text")
    return b


def _url(tmp_path: Path) -> str:
    return (tmp_path / "remote").as_uri()


def _blobs(cache: Path) -> set[str]:
    return {p.name for p in (cache / "blobs").rglob("*") if p.is_file() and not p.name.startswith(".")}


def _first_cite(b: laceleaf.Bucket) -> Any:
    ref = b.sql("SELECT cite FROM pages_text_evidence ORDER BY result_ref LIMIT 1").fetchall()[0][0]
    return b.read(str(ref))


def _doc0(b: laceleaf.Bucket) -> str:
    return str(b.sql("SELECT unit_ref FROM files WHERE file = 'doc0.pdf'").fetchall()[0][0])


def _page1(b: laceleaf.Bucket) -> bytes:
    return b.render_page(_doc0(b), page=1).read_bytes()


def _count(b: laceleaf.Bucket, rel: str) -> int:
    return int(b.sql(f"SELECT count(*) FROM {rel}").fetchall()[0][0])


def test_publish_then_open_matches_the_source(tmp_path: Path) -> None:
    src = _desk(tmp_path)
    url = _url(tmp_path)
    sent = src.publish(url)
    assert sent["sent"] > 0 and sent["skipped"] == 0 and sent["bytes"] > 0 and sent["seconds"] >= 0
    assert json.loads((tmp_path / "remote" / "latest").read_text())["version"] == src.store.manifest["version"]

    with laceleaf.open(url, cache=tmp_path / "cache") as copy:
        assert copy.pulled["revision"] == src.store.manifest["version"]
        for sql in ("SELECT id, text FROM t ORDER BY id", "SELECT unit_ref, text FROM pages_text ORDER BY unit_ref"):
            assert copy.sql(sql).fetchall() == src.sql(sql).fetchall()
        hits = lambda b: sorted(map(str, b.search("pages_text", "Invoice", column="text").fetchall()))  # noqa: E731
        assert hits(copy) == hits(src) and hits(src)
        assert _page1(copy) == _page1(src)
        mine, theirs = _first_cite(copy), _first_cite(src)
        assert mine.quote == theirs.quote
        assert mine.page_image().read_bytes() == theirs.page_image().read_bytes()
        assert copy.file_path(_doc0(copy)).read_bytes() == src.file_path(_doc0(src)).read_bytes()
        assert "<img" in mine.show().markup
    src.close()


def test_originals_are_fetched_lazily_and_once(tmp_path: Path) -> None:
    src = _desk(tmp_path)
    url = _url(tmp_path)
    src.publish(url)
    cache = tmp_path / "cache"
    with laceleaf.open(url, cache=cache) as copy:
        assert _count(copy, "pages_text") == 6
        assert _blobs(cache) == set()
        _first_cite(copy).show()
        assert len(_blobs(cache)) == 1
        _first_cite(copy).show()
        assert len(_blobs(cache)) == 1
    with laceleaf.open(url, cache=tmp_path / "all", originals="all") as copy:
        assert len(_blobs(tmp_path / "all")) == 3
    src.close()


def _web_file_names(remote_dir: Path) -> set[str]:
    latest = json.loads((remote_dir / "latest").read_text())
    manifest = json.loads((remote_dir / "manifests" / f"{latest['manifest']}.json").read_text())
    web = manifest.get("web") or {}
    paths = [
        *(web.get("relations") or {}).values(),
        *(web.get("status_relations") or {}).values(),
        *([web["citations"]] if web.get("citations") else ()),
    ]
    return {Path(p).name for p in paths}


def test_second_publish_sends_and_pulls_only_the_delta(tmp_path: Path) -> None:
    src = _desk(tmp_path)
    url = _url(tmp_path)
    first = src.publish(url)
    remote_dir = tmp_path / "remote"
    remote_files = remote_dir / "files"
    published = {p.name for p in remote_files.iterdir()}
    m1 = json.loads((remote_dir / "manifests" / f"{first['edition']}.json").read_text())
    non_pulled_1 = {m1["read"]["file"]} | _web_file_names(remote_dir)
    cache = tmp_path / "cache"
    with laceleaf.open(url, cache=cache, originals="all") as copy:
        assert copy.pulled["fetched"] == len(published - non_pulled_1) + 1   # every catalog part & original, plus manifest
    again = src.publish(url)   # nothing new, and `latest` already names this manifest
    assert (again["sent"], again["edition"]) == (0, first["edition"])

    src.add_files("files", [make_pdf(tmp_path / "new.pdf", ["Invoice 9 total 109"])])
    src.pages("files").run(page_text, into="pages_text")
    second = src.publish(url)
    new = {p.name for p in remote_files.iterdir()} - published
    # the new files (one original, the new parts, flat web parquets, a read database), a manifest, its source index and `latest`
    assert second["sent"] == len(new) + 3
    assert sorted(n.rsplit(".", 1)[1] for n in new if not n.endswith(".parquet")) == ["duckdb", "pdf"]

    m2 = json.loads((remote_dir / "manifests" / f"{second['edition']}.json").read_text())
    non_pulled_2 = ({m2["read"]["file"]} | _web_file_names(remote_dir)) & new
    with laceleaf.open(url, cache=cache, originals="all") as copy:
        assert copy.pulled["fetched"] == len(new - non_pulled_2) + 1   # the new parts & original, plus manifest
        assert _count(copy, "pages_text") == 7
    with laceleaf.open(url, cache=cache) as copy:
        assert copy.pulled["fetched"] == 0
    src.close()


def test_interrupted_publish_leaves_the_previous_version(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src = _desk(tmp_path)
    url = _url(tmp_path)
    from laceleaf.sources import remote

    src.publish(url)
    v1 = src.store.manifest["version"]
    src.add_table("t", pa.table({"id": [4], "text": ["delta four"]}), key="id")
    src.add_files("files", [make_pdf(tmp_path / "new.pdf", ["Invoice 9 total 109"])])

    real_put = remote.FileRemote.put
    parts_sent = []

    def failing_put(self: Any, key: str, data: Any) -> None:
        if key.endswith(".parquet"):
            parts_sent.append(key)
            if len(parts_sent) == 2:
                raise OSError("connection reset")
        real_put(self, key, data)

    monkeypatch.setattr(remote.FileRemote, "put", failing_put)
    with pytest.raises(OSError, match="connection reset"):
        src.publish(url)
    monkeypatch.undo()

    with laceleaf.open(url, cache=tmp_path / "cache") as copy:
        assert copy.pulled["revision"] == v1
        assert _count(copy, "t") == 3
    src.publish(url)
    with laceleaf.open(url, cache=tmp_path / "cache") as copy:
        assert _count(copy, "t") == 4
    src.close()


def test_handles_pin_their_version_in_a_shared_cache(tmp_path: Path) -> None:
    src = _desk(tmp_path)
    url = _url(tmp_path)
    cache = tmp_path / "cache"
    src.publish(url)
    v1_page = _page1(src)
    v1_cite = _first_cite(src).page_image().read_bytes()
    h1 = laceleaf.open(url, cache=cache)

    corrected = make_pdf(tmp_path / "doc0.pdf", ["Invoice 0 total 999", "Corrected page two"])
    src.add_files("files", [corrected, make_pdf(tmp_path / "new.pdf", ["Invoice 9 total 109"])])
    src.add_table("t", pa.table({"id": [2], "text": ["beta corrected"]}), key="id")
    src.pages("files").run(page_text, into="pages_text")
    src.publish(url)
    v2_page = _page1(src)
    assert v2_page != v1_page
    h2 = laceleaf.open(url, cache=cache)

    assert h1.sql("SELECT text FROM t WHERE id = 2").fetchall() == [("beta two",)]
    assert h2.sql("SELECT text FROM t WHERE id = 2").fetchall() == [("beta corrected",)]
    assert (_count(h1, "pages_text"), _count(h2, "pages_text")) == (6, 7)
    assert _page1(h1) == v1_page
    assert _page1(h2) == v2_page
    assert _first_cite(h1).page_image().read_bytes() == v1_cite
    h1.close()
    h2.close()
    src.close()


def test_a_corrupted_blob_raises_and_is_not_kept(tmp_path: Path) -> None:
    src = _desk(tmp_path)
    url = _url(tmp_path)
    src.publish(url)
    blob = next((tmp_path / "remote" / "files").glob("*.pdf"))
    blob.write_bytes(b"%PDF-1.4 tampered")
    cache = tmp_path / "cache"
    with pytest.raises(laceleaf.LaceleafError) as err:
        laceleaf.open(url, cache=cache, originals="all")
    assert err.value.code == "corrupt_blob" and "sha256" in str(err.value) and blob.name in str(err.value)
    assert _blobs(cache) == set() and not list((cache / "snapshots").glob("*.json"))

    with laceleaf.open(url, cache=cache) as copy:   # lazily, the one bad original is refused when it is read
        sha = blob.name.partition(".")[0]
        ref = copy.sql(f"SELECT unit_ref FROM files WHERE sha256 = '{sha}'").fetchall()[0][0]
        with pytest.raises(laceleaf.LaceleafError) as err:
            copy.render_page(ref, page=1)
        assert err.value.code == "corrupt_blob"
        assert _blobs(cache) == set()
    assert hashlib.sha256(blob.read_bytes()).hexdigest() != sha
    src.close()


def test_writes_on_a_remote_handle_raise_read_only(tmp_path: Path) -> None:
    src = _desk(tmp_path)
    url = _url(tmp_path)
    src.publish(url)
    with laceleaf.open(url, cache=tmp_path / "cache") as copy:
        for write in (
            lambda: copy.add_table("t", pa.table({"id": [9], "text": ["x"]}), key="id"),
            lambda: copy.add_files("files", [make_pdf(tmp_path / "x.pdf", 1)]),
            lambda: copy.pages("files").run(page_text, into="more"),
            lambda: copy.snapshot("s"),
            lambda: copy.drop("t"),
        ):
            with pytest.raises(laceleaf.LaceleafError) as err:
                write()
            assert err.value.code == "read_only"
    src.close()


def test_s3_without_boto3_says_what_to_install(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "boto3", None)
    with pytest.raises(laceleaf.LaceleafError) as err:
        laceleaf.open("s3://some-bucket/desk", cache=tmp_path / "cache")
    assert err.value.code == "missing_dependency" and "laceleaf[s3]" in str(err.value)


def test_s3_without_credentials_names_the_variable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "boto3", type(sys)("boto3"))
    monkeypatch.delenv("AWS_ACCESS_KEY_ID", raising=False)
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "x")
    with pytest.raises(laceleaf.LaceleafError) as err:
        laceleaf.open("s3://some-bucket/desk", cache=tmp_path / "cache")
    assert err.value.code == "missing_credentials" and "AWS_ACCESS_KEY_ID" in str(err.value)


def test_building_citations_fetches_no_originals(tmp_path: Path) -> None:
    src = _desk(tmp_path)
    url = _url(tmp_path)
    src.publish(url)
    cache = tmp_path / "cache"
    with laceleaf.open(url, cache=cache) as copy:
        cites = [r["cite"][0] for r in copy["pages_text"].rows()]
        assert len({c.path for c in cites}) == 3 and all(c.quote for c in cites)
        refs = [str(r) for (r,) in copy.sql("SELECT cite FROM pages_text_evidence").fetchall()]
        assert len([copy.read(ref) for ref in refs]) == 6
        assert _blobs(cache) == set()
        copy.read(refs[0]).show()
        assert len(_blobs(cache)) == 1
        kept = copy.read(next(r for r in refs if copy.read(r).path != copy.read(refs[0]).path))
    assert kept.highlights()   # after close, its original is still fetched on first use
    assert len(_blobs(cache)) == 2
    src.close()


def _one_row(tmp_path: Path, name: str) -> laceleaf.Bucket:
    b = laceleaf.open(tmp_path / name, create=True)
    b.add_table("t", pa.table({"id": [1], "who": [name]}), key="id")
    return b


def test_a_cache_belongs_to_one_remote(tmp_path: Path) -> None:
    alpha, beta = _one_row(tmp_path, "alpha"), _one_row(tmp_path, "beta")
    alpha.publish((tmp_path / "r-alpha").as_uri())
    beta.publish((tmp_path / "r-beta").as_uri())
    assert alpha.store.manifest["version"] == beta.store.manifest["version"]
    cache = tmp_path / "cache"
    with laceleaf.open((tmp_path / "r-alpha").as_uri(), cache=cache) as copy:
        assert copy.sql("SELECT who FROM t").fetchall() == [("alpha",)]
    with pytest.raises(laceleaf.LaceleafError) as err:
        laceleaf.open((tmp_path / "r-beta").as_uri(), cache=cache)
    assert "r-alpha" in str(err.value) and "cache=" in str(err.value)
    alpha.close()
    beta.close()


def test_a_second_owner_at_the_same_version_replaces_latest(tmp_path: Path) -> None:
    alpha, beta = _one_row(tmp_path, "alpha"), _one_row(tmp_path, "beta")
    url = _url(tmp_path)
    alpha.publish(url)
    with laceleaf.open(url, cache=tmp_path / "c1") as copy:
        assert copy.sql("SELECT who FROM t").fetchall() == [("alpha",)]
    beta.publish(url)
    with laceleaf.open(url, cache=tmp_path / "c2") as copy:
        assert copy.sql("SELECT who FROM t").fetchall() == [("beta",)]
    with laceleaf.open(url, cache=tmp_path / "c1") as copy:   # a cache that pulled alpha moves on too
        assert copy.sql("SELECT who FROM t").fetchall() == [("beta",)]
    alpha.close()
    beta.close()


def test_republishing_an_owner_moves_latest_back_and_open_readers_stay(tmp_path: Path) -> None:
    alpha, beta = _one_row(tmp_path, "alpha"), _one_row(tmp_path, "beta")
    url = _url(tmp_path)
    alpha.publish(url)
    beta.publish(url)
    reader = laceleaf.open(url, cache=tmp_path / "cache")
    assert reader.sql("SELECT who FROM t").fetchall() == [("beta",)]
    again = alpha.publish(url)
    assert again["sent"] == 1   # `latest` only: alpha's edition is there
    assert reader.sql("SELECT who FROM t").fetchall() == [("beta",)]
    with laceleaf.open(url, cache=tmp_path / "cache") as fresh:
        assert fresh.sql("SELECT who FROM t").fetchall() == [("alpha",)]
    assert reader.sql("SELECT who FROM t").fetchall() == [("beta",)]
    reader.close()
    alpha.close()
    beta.close()


