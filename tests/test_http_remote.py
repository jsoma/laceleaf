import http.server
import threading
from collections.abc import Iterator
from pathlib import Path

import pytest

import laceleaf
from laceleaf import LaceleafError


class _Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        pass

    def do_GET(self) -> None:
        if self.path.endswith("/broken/latest"):
            self.send_error(500)
            return
        super().do_GET()


@pytest.fixture
def served(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[str, Path]]:
    monkeypatch.setenv("LACELEAF_REMOTE_CACHE", str(tmp_path / "remote-cache"))
    site = tmp_path / "site"
    site.mkdir()
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), lambda *a: _Quiet(*a, directory=str(site)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/edition", site / "edition"
    finally:
        server.shutdown()
        server.server_close()


def _publish(tmp_path: Path, dest: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "memo.txt").write_text("the harbor permit was approved", encoding="utf-8")
    (docs / "scan.bin").write_bytes(bytes(range(256)) * 8)
    b = laceleaf.open(tmp_path / "src.bucket", create=True)
    b.sync_folder("files", docs)
    b.add_table("clips", [{"id": 1, "note": "harbor"}], key="id")
    b.publish(dest.as_uri())
    b.close()


def test_open_reads_an_edition_served_over_http(tmp_path: Path, served: tuple[str, Path]) -> None:
    url, dest = served
    _publish(tmp_path, dest)
    copy = laceleaf.open(url, cache=tmp_path / "cache")
    try:
        assert copy["clips"].rows()[0]["note"] == "harbor"
        assert copy.file_path("files", "memo.txt").read_text(encoding="utf-8") == "the harbor permit was approved"
        assert copy.file_path("files", "scan.bin").read_bytes() == bytes(range(256)) * 8
    finally:
        copy.close()


def test_attach_mounts_an_http_edition_under_local_work(tmp_path: Path, served: tuple[str, Path]) -> None:
    url, dest = served
    _publish(tmp_path, dest)
    mine = laceleaf.open(tmp_path / "mine.bucket", create=True)
    try:
        mine.attach("demo", url)
        assert mine.sql("SELECT note FROM demo.clips").fetchall() == [("harbor",)]
        mine.add_table("notes", [{"id": 1, "text": "local"}], key="id")
    finally:
        mine.close()


def test_missing_http_edition_says_nothing_was_published(tmp_path: Path, served: tuple[str, Path]) -> None:
    url, _ = served
    with pytest.raises(LaceleafError) as e:
        laceleaf.open(url, cache=tmp_path / "cache")
    assert e.value.code == "bucket_not_found" and url in str(e.value)


def test_a_server_error_or_dead_host_is_unreachable(tmp_path: Path, served: tuple[str, Path]) -> None:
    url, _ = served
    with pytest.raises(LaceleafError) as e:
        laceleaf.open(url.replace("/edition", "/broken"), cache=tmp_path / "c1")
    assert e.value.code == "unreachable" and "500" in str(e.value)
    with pytest.raises(LaceleafError) as e:
        laceleaf.open("http://127.0.0.1:9/edition", cache=tmp_path / "c2")
    assert e.value.code == "unreachable"


@pytest.mark.parametrize("suffix", ["?v=1", "#top"])
def test_a_query_or_fragment_is_refused(tmp_path: Path, served: tuple[str, Path], suffix: str) -> None:
    url, _ = served
    with pytest.raises(LaceleafError) as e:
        laceleaf.open(url + suffix, cache=tmp_path / "cache")
    assert e.value.code == "invalid_argument"


def test_http_remote_refuses_publish(tmp_path: Path, served: tuple[str, Path]) -> None:
    url, _ = served
    b = laceleaf.open(tmp_path / "b.bucket", create=True)
    try:
        b.add_table("t", [{"id": 1}], key="id")
        with pytest.raises(LaceleafError) as e:
            b.publish(url)
        assert e.value.code == "read_only"
    finally:
        b.close()
