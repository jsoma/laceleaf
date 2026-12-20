import functools
import http.server
import threading
from collections.abc import Iterator
from pathlib import Path

import pytest

import laceleaf
from laceleaf import LaceleafError


@pytest.fixture
def served(tmp_path: Path) -> Iterator[tuple[str, Path]]:
    site = tmp_path / "site"
    site.mkdir()
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(site))
    handler.log_message = lambda *a, **k: None  # type: ignore[method-assign]
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/edition", site / "edition"
    finally:
        server.shutdown()


def _publish(tmp_path: Path, dest: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "memo.txt").write_text("the harbor permit was approved", encoding="utf-8")
    b = laceleaf.open(tmp_path / "src.bucket", create=True)
    b.sync_folder("files", docs)
    b.add_table("clips", [{"id": 1, "note": "harbor"}], key="id")
    b.publish(dest.as_uri())
    b.close()


def test_open_reads_an_edition_served_over_http(tmp_path: Path, served: tuple[str, Path]) -> None:
    url, dest = served
    _publish(tmp_path, dest)
    copy = laceleaf.open(url, cache=tmp_path / "cache")
    assert copy["clips"].rows()[0]["note"] == "harbor"
    assert copy.file_path("files", "memo.txt").read_text(encoding="utf-8") == "the harbor permit was approved"


def test_attach_mounts_an_http_edition_under_local_work(tmp_path: Path, served: tuple[str, Path]) -> None:
    url, dest = served
    _publish(tmp_path, dest)
    mine = laceleaf.open(tmp_path / "mine.bucket", create=True)
    mine.attach("demo", url)
    assert mine.sql("SELECT note FROM demo.clips").fetchall() == [("harbor",)]
    mine.add_table("notes", [{"id": 1, "text": "local"}], key="id")


def test_missing_http_edition_says_nothing_was_published(tmp_path: Path, served: tuple[str, Path]) -> None:
    url, _ = served
    with pytest.raises(LaceleafError) as e:
        laceleaf.open(url, cache=tmp_path / "cache")
    assert e.value.code == "bucket_not_found" and url in str(e.value)


def test_http_remote_refuses_publish(tmp_path: Path, served: tuple[str, Path]) -> None:
    url, _ = served
    b = laceleaf.open(tmp_path / "b.bucket", create=True)
    b.add_table("t", [{"id": 1}], key="id")
    with pytest.raises(LaceleafError) as e:
        b.publish(url)
    assert e.value.code == "read_only"
