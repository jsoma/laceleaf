"""lane B: the public file API (`add_files`, `sync_folder`, `drop_files`, `format_views`, `file_path`,
`render_page`) through `laceleaf.open`.

These carry the file-behaviour halves of kept tests whose other halves need the run loop, splitters or the old
manifest. A "no write" check reads the catalog head revision instead of the old manifest version and inode.
"""
from __future__ import annotations

import gc
import hashlib
import os
import shutil
import time
import weakref
from collections import UserList
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow as pa
import pytest
from conftest import make_pdf, make_wav
from PIL import Image

import laceleaf
from laceleaf.media import blobs
from laceleaf.storage.refs import page_ref


def _head(b: laceleaf.Bucket) -> int:
    return b.catalog.head_revision()


def _scopes(b: laceleaf.Bucket, name: str = "files") -> dict[str, str | None]:
    return dict(b.sql(f"SELECT file, scope FROM {name}").fetchall())


def test_sync_keeps_added_at_counts_changes_and_refuses_bad_directories(b, tmp_path):
    drop = tmp_path / "drop"
    drop.mkdir()
    make_pdf(drop / "a.pdf", ["Alpha text"])
    make_pdf(drop / "b.pdf", ["Beta text"])
    s1 = b.sync_folder("inbox", drop).summary
    assert (s1.added, s1.changed, s1.removed, s1.unchanged) == (2, 0, 0, 0)
    first = dict(b.sql("SELECT file, added_at FROM inbox").fetchall())
    assert sorted(first) == ["a.pdf", "b.pdf"] and all(first.values())

    time.sleep(0.02)
    head = _head(b)
    s2 = b.sync_folder("inbox", drop).summary
    assert (s2.added, s2.changed, s2.removed, s2.unchanged) == (0, 0, 0, 2)
    assert _head(b) == head
    assert dict(b.sql("SELECT file, added_at FROM inbox").fetchall()) == first

    make_pdf(drop / "b.pdf", ["Beta text updated"])
    shutil.copyfile(drop / "b.pdf", drop / "b_copy.pdf")
    (drop / "a.pdf").unlink()
    s3 = b.sync_folder("inbox", drop).summary
    assert (s3.added, s3.changed, s3.removed, s3.unchanged) == (1, 1, 1, 0)
    after = dict(b.sql("SELECT file, added_at FROM inbox").fetchall())
    assert after["b.pdf"] == first["b.pdf"] and after["b_copy.pdf"] > first["b.pdf"]
    assert any("b_copy.pdf: same bytes as b.pdf" in n for n in s3.notices)

    for bad in (tmp_path / "does_not_exist", drop / "b.pdf"):
        with pytest.raises(laceleaf.LaceleafError) as err:
            b.sync_folder("inbox", bad)
        assert err.value.code == "invalid_argument"
    if os.geteuid() != 0:
        locked = tmp_path / "no_read"
        locked.mkdir()
        locked.chmod(0)
        try:
            with pytest.raises(laceleaf.LaceleafError) as err:
                b.sync_folder("inbox", locked)
            assert err.value.code == "invalid_argument"
        finally:
            locked.chmod(0o755)
    assert sorted(after) == sorted(r[0] for r in b.sql("SELECT file FROM inbox").fetchall())

    (drop / "b.pdf").unlink()
    (drop / "b_copy.pdf").unlink()
    s4 = b.sync_folder("inbox", drop).summary
    assert (s4.added, s4.changed, s4.removed, s4.unchanged) == (0, 0, 2, 0)
    assert b.sql("SELECT count(*) FROM inbox").fetchone() == (0,)


def test_sync_skips_a_bucket_nested_in_the_folder_and_refuses_its_subtree(tmp_path):
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    make_pdf(inbox / "a.pdf", ["Alpha"])
    with laceleaf.open(inbox / "state", create=True) as b:
        assert b.sync_folder("docs", inbox).summary.added == 1
        b.add_table("t", pa.table({"id": [1]}), key="id")
        s = b.sync_folder("docs", inbox).summary
        assert (s.added, s.changed, s.removed, s.unchanged) == (0, 0, 0, 1)
        for inside in (inbox / "state", inbox / "state" / "data"):
            with pytest.raises(laceleaf.LaceleafError) as err:
                b.sync_folder("docs", inside)
            assert err.value.code == "invalid_argument"
        assert b.sql("SELECT file FROM docs").fetchall() == [("a.pdf",)]


def test_second_synced_folder_and_prefix_change_are_refused_without_mutating(tmp_path):
    dir_a, dir_b = tmp_path / "dir_a", tmp_path / "dir_b"
    (dir_a / "courts").mkdir(parents=True)
    dir_b.mkdir()
    (dir_a / "courts" / "a.txt").write_text("from A\n")
    (dir_b / "b.txt").write_text("from B\n")
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.sync_folder("files", dir_a, prefix="county")
        assert _scopes(b) == {"county/courts/a.txt": "county"}

        head = _head(b)
        s = b.sync_folder("files", dir_a, prefix="county").summary
        assert (s.added, s.changed, s.removed, s.unchanged) == (0, 0, 0, 1)
        assert _head(b) == head

        with pytest.raises(laceleaf.LaceleafError, match="already mirrors") as err_other:
            b.sync_folder("files", dir_b, prefix="county/courts")
        assert err_other.value.code == "invalid_argument"
        with pytest.raises(laceleaf.LaceleafError, match="prefix") as err_prefix:
            b.sync_folder("files", dir_a, prefix="other")
        assert err_prefix.value.code == "invalid_argument"
        assert _scopes(b) == {"county/courts/a.txt": "county"} and _head(b) == head

        # Separate collections keep each synced folder completely independent.
        b.sync_folder("courts", dir_b, prefix="county/courts")
        assert _scopes(b, "courts") == {"county/courts/b.txt": "county/courts"}

        (dir_a / "courts" / "a.txt").unlink()
        assert b.sync_folder("files", dir_a, prefix="county").summary.removed == 1
        assert _scopes(b) == {}
        assert _scopes(b, "courts") == {"county/courts/b.txt": "county/courts"}


def test_single_folder_resync_and_format_views_write_nothing_and_refuse_child_scope(tmp_path):
    root_dir = tmp_path / "root"
    (root_dir / "sub").mkdir(parents=True)
    (root_dir / "top.txt").write_text("top\n")
    (root_dir / "sub" / "nested.txt").write_text("nested\n")
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.sync_folder("files", root_dir)
        with pytest.raises(laceleaf.LaceleafError, match="already mirrors") as err:
            b.sync_folder("files", root_dir / "sub", prefix="sub")
        assert err.value.code == "invalid_argument"
        s = b.sync_folder("files", root_dir).summary
        assert (s.added, s.changed, s.removed, s.unchanged) == (0, 0, 0, 2)
        b.format_views("files")
        head = _head(b)
        b.sync_folder("files", root_dir)
        b.format_views("files")
        assert _head(b) == head


def test_format_views_commit_together_refuse_a_table_and_replace_a_differing_view(b, tmp_path):
    (tmp_path / "note.txt").write_text("hello\n")
    b.add_files("files", [tmp_path / "note.txt"])
    b.save_view("pdfs", "SELECT 777 AS important")
    b.add_table("text", [{"id": 1}], key="id")
    head = _head(b)
    with pytest.raises(laceleaf.LaceleafError) as err:
        b.format_views("files")
    assert err.value.code == "name_collision"
    assert b.sql("SELECT important FROM pdfs").fetchall() == [(777,)]
    assert set(b.names("view")) == {"pdfs"} and _head(b) == head

    b.drop("text")
    head = _head(b)
    out = b.format_views("files")
    assert set(out) == {"pdfs", "images", "audio", "video", "text"}
    assert _head(b) == head + 1
    assert out["text"].project("file").fetchall() == [("note.txt",)]
    assert b.sql("SELECT count(*) FROM pdfs").fetchone() == (0,)
    b.format_views("files")
    assert _head(b) == head + 1

    with pytest.raises(laceleaf.LaceleafError) as err:
        b.format_views("nope")
    assert err.value.code == "unknown_name"


def test_file_path_by_ref_page_and_name_refuses_superseded_and_dropped_files(b, tmp_path):
    sub = tmp_path / "sub"
    sub.mkdir()
    pdf = make_pdf(sub / "case.pdf", ["Page one", "Page two"])
    raw = pdf.read_bytes()
    b.add_files("inbox", [pdf], root=tmp_path)
    ref = b.sql("SELECT unit_ref FROM inbox WHERE file = 'sub/case.pdf'").fetchone()[0]
    by_ref, by_page, by_name = b.file_path(ref), b.file_path(page_ref(ref, 2)), b.file_path("inbox", "sub/case.pdf")
    assert by_ref == by_page == by_name
    assert by_ref.is_relative_to(b.path / "blobs") and by_ref.read_bytes() == raw
    assert b.file_path("inbox", "sub//case.pdf") == by_ref

    make_pdf(pdf, ["Replaced content"])
    b.add_files("inbox", [pdf], root=tmp_path)
    with pytest.raises(laceleaf.LaceleafError) as err:
        b.file_path(ref)
    assert err.value.code == "gone"
    new_ref = b.sql("SELECT unit_ref FROM inbox").fetchone()[0]
    assert new_ref != ref and b.file_path(new_ref).read_bytes() == pdf.read_bytes()

    with pytest.raises(laceleaf.LaceleafError) as err:
        b.file_path("inbox", "sub/nonexistent.pdf")
    assert err.value.code == "unknown_ref"
    with pytest.raises(laceleaf.LaceleafError) as err:
        b.file_path("not_a_ref")
    assert err.value.code == "unknown_ref"
    b.drop_files("inbox", "sub/case.pdf")
    with pytest.raises(laceleaf.LaceleafError) as err:
        b.file_path(new_ref)
    assert err.value.code == "gone"


def test_page_cache_lock_is_shared_while_active_and_released_after_use(tmp_path):
    key = str(tmp_path / "page.png")
    lock = blobs._page_cache_lock(key)
    ref = weakref.ref(lock)
    with lock, ThreadPoolExecutor(max_workers=1) as pool:
        assert pool.submit(blobs._page_cache_lock, key).result() is lock
    del lock
    gc.collect()
    assert ref() is None


def test_render_page_caches_by_bytes_and_dpi_and_refuses_bad_input_and_dropped_files(b, tmp_path):
    pdf = make_pdf(tmp_path / "doc.pdf", ["Shared render"])
    shutil.copyfile(pdf, tmp_path / "doc_copy.pdf")
    b.add_files("inbox", [pdf, tmp_path / "doc_copy.pdf"], root=tmp_path)
    refs = dict(b.sql("SELECT file, unit_ref FROM inbox").fetchall())
    png_a = b.render_page(page_ref(refs["doc.pdf"], 1), dpi=50)
    png_b = b.render_page(page_ref(refs["doc_copy.pdf"], 1), dpi=50)
    assert png_a == png_b == b.render_page(refs["doc.pdf"], dpi=50, page=1)
    assert png_a.read_bytes().startswith(b"\x89PNG") and png_a.is_relative_to(b.path / "cache" / "pages")
    assert b.render_page(refs["doc.pdf"], dpi=60, page=1) != png_a

    for kwargs in ({}, {"dpi": 0}, {"page": 2}, {"page": 0}):
        with pytest.raises(laceleaf.LaceleafError) as err:
            b.render_page(refs["doc.pdf"], **kwargs)
        assert err.value.code == "invalid_argument"
    b.drop_files("inbox", "doc.pdf")
    with pytest.raises(laceleaf.LaceleafError) as err:
        b.render_page(page_ref(refs["doc.pdf"], 1), dpi=50)
    assert err.value.code == "gone"


def test_a_snapshot_handle_renders_outside_the_bucket_and_refuses_file_writes(b, tmp_path):
    b.add_files("packets", [make_pdf(tmp_path / "p.pdf", ["Alpha"])])
    b.snapshot("s")
    path = b.path
    b.close()
    with laceleaf.open(path, snapshot="s") as old:
        ref = old.sql("SELECT unit_ref FROM packets").fetchone()[0]
        png = old.render_page(ref, page=1, dpi=40)
        assert png.is_file() and path not in png.parents
        calls = [
            lambda: old.add_files("packets", [tmp_path / "p.pdf"]),
            lambda: old.sync_folder("packets", tmp_path, prefix="x"),
            lambda: old.drop_files("packets", "p.pdf"),
            lambda: old.format_views("packets"),
        ]
        for call in calls:
            with pytest.raises(laceleaf.LaceleafError) as err:
                call()
            assert err.value.code == "read_only"


def test_probe_columns_are_projected_into_files(b, tmp_path):
    drop = tmp_path / "drop"
    drop.mkdir()
    make_pdf(drop / "noext_pdf", ["Filing"])
    (drop / "err_404.pdf").write_bytes(b"\xef\xbb\xbf<!-- x -->\n<!DOCTYPE html><html><body>404 %PDF-1.4</body></html>")
    Image.new("RGB", (3, 2)).save(drop / "pixel", format="PNG")
    make_wav(drop / "clip.wav", 0.5)
    (drop / "empty.pdf").write_bytes(b"")
    s = b.sync_folder("files", drop, prefix="foia").summary
    assert any(n.startswith("foia/err_404.pdf: named like pdf but its bytes are text/html") for n in s.notices)
    rows = {
        r[0]: r[1:]
        for r in b.sql("SELECT file, kind, mime, page_count, width, height, has_audio, has_video, blob FROM files").fetchall()
    }
    assert rows["foia/noext_pdf"][:3] == ("pdf", "application/pdf", 1) and rows["foia/noext_pdf"][7].endswith(".pdf")
    assert rows["foia/err_404.pdf"][:2] == ("text", "text/html")
    assert rows["foia/pixel"][:5] == ("image", "image/png", None, 3, 2) and rows["foia/pixel"][7].endswith(".png")
    assert rows["foia/clip.wav"][0] == "audio" and rows["foia/clip.wav"][5:7] == (True, False)
    empty = b.sql("SELECT kind, page_count, error FROM files WHERE file = 'foia/empty.pdf'").fetchone()
    assert empty[:2] == ("pdf", None) and empty[2]


def test_glob_directory_userlist_and_default_root(b, tmp_path):
    make_pdf(tmp_path / "a.pdf", ["One"])
    make_pdf(tmp_path / "b.pdf", ["Two"])
    assert b.add_files("docs", str(tmp_path / "*.pdf")).summary.added == 2
    with pytest.raises(laceleaf.LaceleafError) as err:
        b.add_files("docs", str(tmp_path / "*.doesnotexist"))
    assert err.value.code == "invalid_argument"

    (tmp_path / "more").mkdir()
    (tmp_path / "more" / "c.txt").write_text("three")
    assert b.add_files("docs", UserList([tmp_path / "more" / "c.txt"])).summary.added == 1
    assert sorted(r[0] for r in b.sql("SELECT file FROM docs").fetchall()) == ["a.pdf", "b.pdf", "more/c.txt"]
    outside = tmp_path.parent / f"{tmp_path.name}_outside.txt"
    outside.write_text("elsewhere")
    # Explicit root= still refuses files outside it; without root=, non-colliding outside files are accepted.
    with pytest.raises(laceleaf.LaceleafError, match="not inside"):
        b.add_files("docs", [outside], root=tmp_path)
    assert b.add_files("docs", [outside]).summary.added == 1
    assert outside.name in {r[0] for r in b.sql("SELECT file FROM docs").fetchall()}
    assert b.drop_files("docs", UserList(["a.pdf", "b.pdf"])).removed == 2

    assert b.add_files("dir_docs", tmp_path / "more").summary.added == 1
    assert b.sql("SELECT file FROM dir_docs").fetchall() == [("c.txt",)]


def test_drop_files_checks_every_path_first_and_never_reissues_an_entity(b, tmp_path):
    (tmp_path / "a.txt").write_text("a")
    (tmp_path / "b.txt").write_text("b")
    b.add_files("notes", [tmp_path / "a.txt", tmp_path / "b.txt"])
    refs = dict(b.sql("SELECT file, unit_ref FROM notes").fetchall())
    head = _head(b)
    with pytest.raises(laceleaf.LaceleafError) as err:
        b.drop_files("notes", ["a.txt", "missing.txt"])
    assert err.value.code == "invalid_argument" and _head(b) == head
    d = b.drop_files("notes", ["a.txt"])
    assert (d.removed, d.unchanged) == (1, 1)
    assert dict(b.sql("SELECT file, unit_ref FROM notes").fetchall()) == {"b.txt": refs["b.txt"]}
    b.add_files("notes", [tmp_path / "a.txt"])
    again = b.sql("SELECT unit_ref FROM notes WHERE file = 'a.txt'").fetchone()[0]
    assert again.rpartition(".")[0] != refs["a.txt"].rpartition(".")[0]
    with pytest.raises(laceleaf.LaceleafError) as err:
        b.drop_files("nope", "a.txt")
    assert err.value.code == "unknown_name"


def test_a_snapshot_handle_resolves_file_paths_at_its_own_revision(tmp_path):
    """Codex B1 review (#7859): both file_path overloads read the snapshot, not the head."""
    f = tmp_path / "a.txt"
    f.write_text("original")
    gone = tmp_path / "gone.txt"
    gone.write_text("dropped later")
    with laceleaf.open(tmp_path / "desk", create=True) as b:
        b.add_files("docs", [f, gone])
        ref = b.sql("SELECT unit_ref FROM docs WHERE file = 'a.txt'").fetchone()[0]
        b.snapshot("before")
        f.write_text("correction")
        b.add_files("docs", [f])
        b.drop_files("docs", "gone.txt")
        with laceleaf.open(tmp_path / "desk", snapshot="before") as s:
            assert s.file_path(ref).read_text() == "original"
            assert s.file_path("docs", "a.txt").read_text() == "original"
            assert s.file_path("docs", "gone.txt").read_text() == "dropped later"
        assert b.file_path("docs", "a.txt").read_text() == "correction"


def test_a_drop_keeps_a_file_another_handle_added_meanwhile(tmp_path, monkeypatch):
    import laceleaf.sources.files as files

    a, c = tmp_path / "a.txt", tmp_path / "c.txt"
    a.write_text("a")
    c.write_text("c")
    with laceleaf.open(tmp_path / "desk", create=True) as b, laceleaf.open(tmp_path / "desk") as w:
        b.add_files("docs", [a])
        read = files._require

        def interleave(*args):
            state = read(*args)
            w.add_files("docs", [c])
            return state

        monkeypatch.setattr(files, "_require", interleave)
        b.drop_files("docs", "a.txt")
        assert b.sql("SELECT file FROM docs").fetchall() == [("c.txt",)]


def test_a_sync_removal_retries_when_another_handle_syncs_a_new_file_meanwhile(tmp_path, monkeypatch):
    import laceleaf.sources.files as files

    drop = tmp_path / "drop"
    drop.mkdir()
    (drop / "a.txt").write_text("a")
    manual = tmp_path / "c.txt"
    manual.write_text("c")
    with laceleaf.open(tmp_path / "desk", create=True) as b, laceleaf.open(tmp_path / "desk") as w:
        b.sync_folder("docs", drop, prefix="inbox")
        with pytest.raises(laceleaf.LaceleafError, match="synced collection") as err:
            w.add_files("docs", {"manual/c.txt": manual})
        assert err.value.code == "invalid_argument"
        (drop / "a.txt").unlink()
        ingest = files._ingest
        fired: list[bool] = []

        def interleave(*args, **kwargs):
            if not fired:
                fired.append(True)
                (drop / "c.txt").write_text("c")
                w.sync_folder("docs", drop, prefix="inbox")
            return ingest(*args, **kwargs)

        monkeypatch.setattr(files, "_ingest", interleave)
        b.sync_folder("docs", drop, prefix="inbox")
        assert b.sql("SELECT file FROM docs").fetchall() == [("inbox/c.txt",)]


def test_an_unambiguous_move_keeps_its_unit_ref(b, tmp_path):
    drop = tmp_path / "drop"
    drop.mkdir()
    (drop / "a.txt").write_text("same bytes")
    b.sync_folder("docs", drop)
    ref = b.sql("SELECT unit_ref FROM docs").fetchone()[0]
    (drop / "sub").mkdir()
    (drop / "a.txt").rename(drop / "sub" / "moved.txt")
    s = b.sync_folder("docs", drop).summary
    assert (s.added, s.changed, s.unchanged, s.removed) == (0, 0, 1, 0)
    assert b.sql("SELECT file, unit_ref FROM docs").fetchall() == [("sub/moved.txt", ref)]



def _between_scan_and_write(monkeypatch, name: str, action, times: int = 1) -> None:
    """Run `action` after `name` has read the collection and before it writes, on its first `times` calls."""
    import laceleaf.sources.files as files

    real = getattr(files, name)
    calls: list[int] = []
    busy: list[bool] = []

    def hook(*args, **kwargs):
        if busy:  # the other writer's own call goes through the same function
            return real(*args, **kwargs)
        if name == "_require":
            result = real(*args, **kwargs)
        if len(calls) < times:
            calls.append(1)
            busy.append(True)
            try:
                action(len(calls))
            finally:
                busy.clear()
        return result if name == "_require" else real(*args, **kwargs)

    monkeypatch.setattr(files, name, hook)


def _rows(b, name: str = "docs") -> dict[str, tuple[str, str]]:
    return {f: (r, sha) for f, r, sha in b.sql(f"SELECT file, unit_ref, sha256 FROM {name}").fetchall()}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _conflict_notices(summary) -> list[str]:
    return [n for n in summary.notices if "another writer" in n]


def test_a_move_whose_source_was_dropped_meanwhile_retries_as_new_file(tmp_path, monkeypatch):
    """(a) The sync retries after the conflict when another handle dropped a.txt; b is added as a new entity."""
    drop = tmp_path / "drop"
    drop.mkdir()
    (drop / "a.txt").write_text("old bytes")
    with laceleaf.open(tmp_path / "desk", create=True) as b, laceleaf.open(tmp_path / "desk") as w:
        b.sync_folder("docs", drop, prefix="in")
        old_ref = _rows(b)["in/a.txt"][0]
        (drop / "a.txt").rename(drop / "b.txt")

        def drop_a(_):
            w.drop_files("docs", "in/a.txt")

        _between_scan_and_write(monkeypatch, "_ingest", drop_a)
        b.sync_folder("docs", drop, prefix="in")
        rows = _rows(b)
        assert list(rows) == ["in/b.txt"]
        assert rows["in/b.txt"][1] == _sha(b"old bytes")
        assert rows["in/b.txt"][0].rpartition(".")[0] != old_ref.rpartition(".")[0]


def test_a_swap_with_one_side_changed_on_every_attempt_changes_nothing(tmp_path, monkeypatch):
    """(c) A partial swap is all or nothing; after three conflicting attempts the sync gives up with a notice."""
    drop = tmp_path / "drop"
    drop.mkdir()
    (drop / "a.txt").write_text("bytes X")
    (drop / "b.txt").write_text("bytes Y, longer")
    with laceleaf.open(tmp_path / "desk", create=True) as b, laceleaf.open(tmp_path / "desk") as w:
        b.sync_folder("docs", drop, prefix="in")
        (drop / "a.txt").write_text("bytes Y, longer")
        (drop / "b.txt").write_text("bytes X")
        seen: dict[str, tuple] = {}

        def change_a(n):
            payload = f"bytes Z{n} from another writer".encode()
            sha = _sha(payload)
            w.core.write_files(
                "_files__docs",
                [{"file": "in/a.txt", "sha256": sha, "blob": f"{sha}.txt", "scope": "in", "added_at": "2026-01-01T00:00:00+00:00"}],
            )
            seen.clear()
            seen.update(_rows(w))

        _between_scan_and_write(monkeypatch, "_ingest", change_a, times=3)
        s = b.sync_folder("docs", drop, prefix="in").summary
        assert _rows(b) == seen
        assert any("in/a.txt" in n for n in _conflict_notices(s)), s.notices


def test_a_one_off_concurrent_change_is_retried_and_the_sync_completes(tmp_path, monkeypatch):
    """The first attempt's swap conflicts; the rescan sees the other writer's a and the retry completes."""
    drop = tmp_path / "drop"
    drop.mkdir()
    (drop / "a.txt").write_text("bytes X")
    (drop / "b.txt").write_text("bytes Y, longer")
    with laceleaf.open(tmp_path / "desk", create=True) as b, laceleaf.open(tmp_path / "desk") as w:
        b.sync_folder("docs", drop, prefix="in")
        y_ref = _rows(b)["in/b.txt"][0]
        (drop / "a.txt").write_text("bytes Y, longer")
        (drop / "b.txt").write_text("bytes X")

        def change_a(_):
            payload = b"bytes Z from another writer"
            sha = _sha(payload)
            w.core.write_files(
                "_files__docs",
                [{"file": "in/a.txt", "sha256": sha, "blob": f"{sha}.txt", "scope": "in", "added_at": "2026-01-01T00:00:00+00:00"}],
            )

        _between_scan_and_write(monkeypatch, "_ingest", change_a)
        s = b.sync_folder("docs", drop, prefix="in").summary
        assert not _conflict_notices(s), s.notices
        rows = _rows(b)
        assert rows["in/a.txt"] == (y_ref, _sha(b"bytes Y, longer"))
        assert rows["in/b.txt"][1] == _sha(b"bytes X")


def test_a_swap_keeps_each_files_unit_ref_with_its_bytes(b, tmp_path):
    drop = tmp_path / "drop"
    drop.mkdir()
    (drop / "a.txt").write_text("bytes X")
    (drop / "b.txt").write_text("bytes Y, longer")
    b.sync_folder("docs", drop)
    before = {sha: ref for ref, sha in b.sql("SELECT unit_ref, sha256 FROM docs").fetchall()}
    (drop / "a.txt").write_text("bytes Y, longer")
    (drop / "b.txt").write_text("bytes X")
    s = b.sync_folder("docs", drop).summary
    assert (s.added, s.removed) == (0, 0) and not _conflict_notices(s)
    assert {sha: ref for ref, sha in b.sql("SELECT unit_ref, sha256 FROM docs").fetchall()} == before


def test_a_drop_of_a_file_replaced_meanwhile_leaves_the_replacement(tmp_path, monkeypatch):
    """(d) drop_files does not retry: the caller named a file that is no longer the one it saw."""
    a = tmp_path / "a.txt"
    a.write_text("first")
    newer = tmp_path / "newer.txt"
    newer.write_text("replaced meanwhile")
    with laceleaf.open(tmp_path / "desk", create=True) as b, laceleaf.open(tmp_path / "desk") as w:
        b.add_files("docs", {"a.txt": a})
        heads: list[int] = []

        def replace_a(_):
            w.add_files("docs", {"a.txt": newer})
            heads.append(_head(w))

        _between_scan_and_write(monkeypatch, "_require", replace_a)
        d = b.drop_files("docs", "a.txt")
        assert d.removed == 0
        assert _head(b) == heads[0]
        assert any("a.txt" in n for n in _conflict_notices(d)), d.notices
        assert [sha for _, sha in _rows(b).values()] == [_sha(b"replaced meanwhile")]


def test_a_chain_of_renames_keeps_each_files_unit_ref(b, tmp_path):
    """Codex #7898 #1: b->c then a->b in one sync is two rekeys, not an edit of b plus a new c."""
    folder = tmp_path / "in"
    folder.mkdir()
    (folder / "a.txt").write_text("AA")
    (folder / "b.txt").write_text("BB")
    b.sync_folder("docs", folder)
    before = _rows(b)
    (folder / "b.txt").rename(folder / "c.txt")
    (folder / "a.txt").rename(folder / "b.txt")
    b.sync_folder("docs", folder)
    assert _rows(b) == {"b.txt": before["a.txt"], "c.txt": before["b.txt"]}


def test_a_chain_and_a_swap_in_one_sync_keep_every_unit_ref(b, tmp_path):
    folder = tmp_path / "in"
    folder.mkdir()
    for name, text in (("a", "AA"), ("b", "BB"), ("c", "CC"), ("d", "DD")):
        (folder / f"{name}.txt").write_text(text)
    b.sync_folder("docs", folder)
    before = _rows(b)
    (folder / "b.txt").rename(folder / "e.txt")
    (folder / "a.txt").rename(folder / "b.txt")
    (folder / "c.txt").write_text("DD")
    (folder / "d.txt").write_text("CC")
    s = b.sync_folder("docs", folder).summary
    assert (s.added, s.removed) == (0, 0)
    assert _rows(b) == {
        "b.txt": before["a.txt"], "e.txt": before["b.txt"], "c.txt": before["d.txt"], "d.txt": before["c.txt"],
    }


def test_manual_add_on_synced_collection_is_refused(tmp_path):
    """Synced collections reject manual add_files() cleanly."""
    folder = tmp_path / "in"
    folder.mkdir()
    (folder / "base.txt").write_text("base")
    other = tmp_path / "outside.txt"
    other.write_text("manual")
    with laceleaf.open(tmp_path / "desk", create=True) as b:
        b.sync_folder("docs", folder, prefix="in")
        before = _rows(b)
        with pytest.raises(laceleaf.LaceleafError, match="synced collection") as err:
            b.add_files("docs", {"in/new.txt": other})
        assert err.value.code == "invalid_argument"
        assert _rows(b) == before


def test_two_folders_claiming_one_scope_leave_one_mirror(tmp_path, monkeypatch):
    """Codex #7898 #3: another handle registers a folder between this sync's scan and its write. The later sync
    rescans and re-points the collection to its own folder; no file of the other folder is left mixed in."""
    p, q = tmp_path / "first", tmp_path / "second"
    p.mkdir()
    q.mkdir()
    (p / "x").write_text("x")
    (q / "y").write_text("y")
    with laceleaf.open(tmp_path / "desk", create=True) as b, laceleaf.open(tmp_path / "desk") as w:
        _between_scan_and_write(monkeypatch, "_ingest", lambda _: w.sync_folder("docs", q, prefix="in"))
        b.sync_folder("docs", p, prefix="in")
        assert set(_rows(b)) == {"in/x"}


def test_two_first_syncs_of_one_source_leave_one_owner(tmp_path, monkeypatch):
    """#7903: a first sync reserves the collection; a competing first sync of the same source runs before its write.
    The first conflicts, rescans, and re-points the collection to its folder. No mixed scope."""
    p, q = tmp_path / "first", tmp_path / "second"
    p.mkdir()
    q.mkdir()
    (p / "x").write_text("x")
    (q / "y").write_text("y")
    with laceleaf.open(tmp_path / "desk", create=True) as b, laceleaf.open(tmp_path / "desk") as w:
        import laceleaf.sources.files as files

        real_reserve = files._reserve
        fired: list[bool] = []

        def reserve_then_compete(core, collection):
            real_reserve(core, collection)
            if not fired:
                fired.append(True)
                w.sync_folder("docs", q, prefix="in")

        monkeypatch.setattr(files, "_reserve", reserve_then_compete)
        b.sync_folder("docs", p, prefix="in")
        assert set(_rows(b)) == {"in/x"}
        assert {s for (s,) in b.sql("SELECT scope FROM docs").fetchall()} == {"in"}


def test_file_summaries_print_like_v1(b, tmp_path):
    (tmp_path / "a.txt").write_text("a")
    assert str(b.add_files("docs", [tmp_path / "a.txt"]).summary) == "1 added, 0 changed, 0 unchanged, 0 removed"


def test_a_sync_lists_the_folder_after_reading_the_collection(tmp_path, monkeypatch):
    """Codex #7927: another handle syncs new.txt between this sync's listing and its read of the collection.
    A listing taken before the read would make new.txt look removed under a current descriptor."""
    import laceleaf.sources.files as files

    folder = tmp_path / "folder"
    folder.mkdir()
    (folder / "existing.txt").write_text("initial")
    with laceleaf.open(tmp_path / "desk", create=True) as b, laceleaf.open(tmp_path / "desk") as w:
        b.sync_folder("docs", folder)
        scan = files._scan_directory
        fired: list[bool] = []

        def list_then_other_sync(*args, **kwargs):
            listing = scan(*args, **kwargs)
            if not fired:
                fired.append(True)
                (folder / "new.txt").write_text("new")
                w.sync_folder("docs", folder)
            return listing

        monkeypatch.setattr(files, "_scan_directory", list_then_other_sync)
        b.sync_folder("docs", folder)
        assert b.sql("SELECT file FROM docs ORDER BY file").fetchall() == [("existing.txt",), ("new.txt",)]


def test_files_report_structured_probe_errors(tmp_path):
    files = {}
    for name, content in [("empty.pdf", b""), ("broken.pdf", b"%PDF-1.7\ninvalid"), ("good.txt", b"hello")]:
        path = tmp_path / name
        path.write_bytes(content)
        files[name] = path
    with laceleaf.open(tmp_path / "desk", create=True) as bucket:
        bucket.add_files("docs", files)
        assert bucket.names("collection") == {"docs": "collection"}
        assert bucket.sql("SELECT file, code FROM docs ORDER BY file").fetchall() == [
            ("broken.pdf", "corrupt_file"), ("empty.pdf", "empty_file"), ("good.txt", None)
        ]
        assert sorted(row[0] for row in bucket.errors().project("code").fetchall()) == ["corrupt_file", "empty_file"]
