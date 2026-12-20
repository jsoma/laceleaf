"""Phase 2 Friction #9: mixed file sources (`add_files`, `sync_folder`, multiple directories) without prefix friction."""
from __future__ import annotations

from pathlib import Path

import pytest
from conftest import make_pdf

import laceleaf
from laceleaf.errors import LaceleafError


def _head(b: laceleaf.Bucket) -> int:
    return b.catalog.head_revision()


def _page_text(b: laceleaf.Bucket, collection: str, logical: str) -> str:
    pages = b.pages(collection)
    ref = next(r["unit_ref"] for r in pages.rows() if r["file"] == logical)
    return pages.row(ref).text()


def test_sync_folder_refuses_manual_add_and_resyncs_cleanly_after_reopen(tmp_path: Path) -> None:
    """Synced collections reject manual add_files(); separate collections hold manual files cleanly."""
    dir_a = tmp_path / "folder_a"
    url_dir = tmp_path / "url_downloads"
    dir_a.mkdir()
    url_dir.mkdir()

    keep_pdf = make_pdf(dir_a / "keep.pdf", ["Original keep text"])
    drop_pdf = make_pdf(dir_a / "drop.pdf", ["To be removed"])
    url_pdf = make_pdf(url_dir / "fetched.pdf", ["Downloaded from URL"])
    bdir = tmp_path / "bucket"

    with laceleaf.open(bdir, create=True) as b:
        s1 = b.sync_folder("files", dir_a, copy=False).summary
        assert (s1.added, s1.changed, s1.unchanged, s1.removed) == (2, 0, 0, 0)

        rev_before = _head(b)
        with pytest.raises(LaceleafError, match="synced collection") as err:
            b.add_files("files", [url_pdf])
        assert err.value.code == "invalid_argument"
        assert _head(b) == rev_before

        # Separate manual collection holds url_pdf cleanly.
        assert b.add_files("uploads", [url_pdf]).summary.added == 1
        keep_ref_before = b.sql("SELECT unit_ref FROM files WHERE file = 'keep.pdf'").fetchone()[0]

        # Edit keep.pdf and delete drop.pdf inside dir_a, then resync with copy=False, reprobe=True.
        make_pdf(keep_pdf, ["Edited keep text"])
        drop_pdf.unlink()
        s2 = b.sync_folder("files", dir_a, copy=False, reprobe=True).summary
        assert (s2.added, s2.changed, s2.unchanged, s2.removed) == (0, 1, 0, 1)

        rows = dict(b.sql("SELECT file, unit_ref FROM files ORDER BY file").fetchall())
        assert set(rows) == {"keep.pdf"}
        assert rows["keep.pdf"] != keep_ref_before
        assert rows["keep.pdf"].rpartition(".")[0] == keep_ref_before.rpartition(".")[0]
        assert _page_text(b, "files", "keep.pdf") == "Edited keep text"
        assert _page_text(b, "uploads", "fetched.pdf") == "Downloaded from URL"

    # Reopen from disk: resync is a zero-churn no-op and all files remain readable.
    with laceleaf.open(bdir) as b2:
        rev_before = _head(b2)
        s3 = b2.sync_folder("files", dir_a, copy=False, reprobe=True).summary
        assert (s3.added, s3.changed, s3.unchanged, s3.removed) == (0, 0, 1, 0)
        assert _head(b2) == rev_before
        assert {r[0] for r in b2.sql("SELECT file FROM files").fetchall()} == {"keep.pdf"}
        assert _page_text(b2, "files", "keep.pdf") == "Edited keep text"
        assert _page_text(b2, "uploads", "fetched.pdf") == "Downloaded from URL"


def test_add_files_first_refuses_sync_folder(tmp_path: Path) -> None:
    """A collection with manual add_files() entries refuses sync_folder() without mutating."""
    uploads = tmp_path / "uploads"
    dir_a = tmp_path / "dir_a"
    uploads.mkdir()
    dir_a.mkdir()

    upload_pdf = make_pdf(uploads / "upload.pdf", ["Manual upload"])
    make_pdf(dir_a / "synced1.pdf", ["Synced one"])

    with laceleaf.open(tmp_path / "b", create=True) as b:
        assert b.add_files("files", [upload_pdf]).summary.added == 1
        upload_ref = b.sql("SELECT unit_ref FROM files WHERE file = 'upload.pdf'").fetchone()[0]
        rev_before = _head(b)

        with pytest.raises(LaceleafError, match="manually added") as err:
            b.sync_folder("files", dir_a)
        assert err.value.code == "invalid_argument"
        assert _head(b) == rev_before
        assert b.sql("SELECT file, unit_ref, scope FROM files").fetchall() == [("upload.pdf", upload_ref, None)]


def test_add_files_across_multiple_directories_and_collision_rejection(tmp_path: Path) -> None:
    """add_files() accepts files from multiple directories cleanly and refuses colliding basenames."""
    dir1 = tmp_path / "dir1"
    dir2 = tmp_path / "dir2"
    dir3 = tmp_path / "dir3"
    for d in (dir1, dir2, dir3):
        d.mkdir()

    a1 = make_pdf(dir1 / "a.pdf", ["From dir1"])
    b2 = make_pdf(dir2 / "b.pdf", ["From dir2"])
    c3 = make_pdf(dir3 / "c.pdf", ["From dir3"])
    a2 = make_pdf(dir2 / "a.pdf", ["Colliding a.pdf from dir2"])
    a3 = make_pdf(dir3 / "a.pdf", ["Colliding a.pdf from dir3"])
    ok2 = make_pdf(dir2 / "ok.pdf", ["Non-colliding batch sibling"])
    bdir = tmp_path / "bucket"

    with laceleaf.open(bdir, create=True) as b:
        assert b.add_files("files", [a1]).summary.added == 1
        assert b.add_files("files", [b2]).summary.added == 1
        assert b.add_files("files", [c3]).summary.added == 1
        assert sorted(r[0] for r in b.sql("SELECT file FROM files").fetchall()) == ["a.pdf", "b.pdf", "c.pdf"]

        # Unchanged re-add of a file from a second directory is a zero-churn no-op.
        rev = _head(b)
        s_noop = b.add_files("files", [b2]).summary
        assert (s_noop.added, s_noop.changed, s_noop.unchanged) == (0, 0, 1)
        assert _head(b) == rev

        # Editing and re-adding the SAME file from dir2 updates b.pdf cleanly.
        make_pdf(b2, ["Updated from dir2"])
        s_edit = b.add_files("files", [b2]).summary
        assert (s_edit.added, s_edit.changed, s_edit.unchanged) == (0, 1, 0)
        assert _page_text(b, "files", "b.pdf") == "Updated from dir2"

        # Colliding basename from dir2 fails atomically without adding ok.pdf or clobbering dir1/a.pdf.
        rev_before = _head(b)
        with pytest.raises(LaceleafError, match="already exists") as err:
            b.add_files("files", [ok2, a2])
        assert err.value.code == "invalid_argument"
        assert _head(b) == rev_before
        assert sorted(r[0] for r in b.sql("SELECT file FROM files").fetchall()) == ["a.pdf", "b.pdf", "c.pdf"]
        assert _page_text(b, "files", "a.pdf") == "From dir1"

        # Explicit dict disambiguation succeeds cleanly.
        assert b.add_files("files", {"dir2/a.pdf": a2}).summary.added == 1
        assert _page_text(b, "files", "a.pdf") == "From dir1"
        assert _page_text(b, "files", "dir2/a.pdf") == "Colliding a.pdf from dir2"

    # Reopen from disk: collision protection, recorded-path reuse, and same-source updates persist across restarts.
    with laceleaf.open(bdir) as b2_open:
        # Unrecorded dir3/a.pdf still collides with dir1's a.pdf.
        with pytest.raises(LaceleafError, match="already exists"):
            b2_open.add_files("files", [a3])
        # Already-recorded dir2/a.pdf reuses its recorded logical path cleanly instead of colliding with a.pdf.
        rev_a2 = _head(b2_open)
        s_a2 = b2_open.add_files("files", [a2]).summary
        assert (s_a2.added, s_a2.changed, s_a2.unchanged) == (0, 0, 1)
        assert _head(b2_open) == rev_a2

        make_pdf(b2, ["Updated after reopen"])
        assert b2_open.add_files("files", [b2]).summary.changed == 1
        assert _page_text(b2_open, "files", "b.pdf") == "Updated after reopen"

        # Dropping a.pdf allows adding dir3/a.pdf under logical name a.pdf cleanly, while dir2/a.pdf keeps dir2/a.pdf.
        assert b2_open.drop_files("files", "a.pdf").removed == 1
        assert b2_open.add_files("files", [a3]).summary.added == 1
        assert _page_text(b2_open, "files", "a.pdf") == "Colliding a.pdf from dir3"
        assert _page_text(b2_open, "files", "dir2/a.pdf") == "Colliding a.pdf from dir2"


def test_add_files_refused_on_synced_collection(tmp_path: Path) -> None:
    """Manual add_files() is refused on a synced collection."""
    dir_a = tmp_path / "dir_a"
    uploads = tmp_path / "uploads"
    dir_a.mkdir()
    uploads.mkdir()

    make_pdf(dir_a / "report.pdf", ["Synced report"])
    upload_collide = make_pdf(uploads / "report.pdf", ["Uploaded colliding report"])

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.sync_folder("files", dir_a)
        rev_before = _head(b)
        with pytest.raises(LaceleafError, match="synced collection") as err:
            b.add_files("files", [upload_collide])
        assert err.value.code == "invalid_argument"
        assert _head(b) == rev_before
        assert _page_text(b, "files", "report.pdf") == "Synced report"


def test_sync_two_distinct_folders_into_separate_collections(tmp_path: Path) -> None:
    """Two folders synced into two collections stay distinct (re-pointing one collection is in test_sync_folder_repoint)."""
    dir_a = tmp_path / "dir_a"
    dir_b = tmp_path / "dir_b"
    dir_a.mkdir()
    dir_b.mkdir()

    make_pdf(dir_a / "a1.pdf", ["A1"])
    make_pdf(dir_a / "a2.pdf", ["A2"])
    make_pdf(dir_b / "b1.pdf", ["B1"])
    make_pdf(dir_b / "b2.pdf", ["B2"])
    bdir = tmp_path / "bucket"

    with laceleaf.open(bdir, create=True) as b:
        sa = b.sync_folder("files_a", dir_a).summary
        assert (sa.added, sa.removed) == (2, 0)

        sb = b.sync_folder("files_b", dir_b).summary
        assert (sb.added, sb.removed) == (2, 0)

        # Unchanged resyncs of both collections are zero-churn no-ops.
        rev2 = _head(b)
        assert b.sync_folder("files_a", dir_a).summary.unchanged == 2
        assert b.sync_folder("files_b", dir_b).summary.unchanged == 2
        assert _head(b) == rev2

        # Deleting a file in dir_a removes only files_a's file.
        (dir_a / "a2.pdf").unlink()
        s_del_a = b.sync_folder("files_a", dir_a).summary
        assert (s_del_a.added, s_del_a.changed, s_del_a.unchanged, s_del_a.removed) == (0, 0, 1, 1)
        assert sorted(r[0] for r in b.sql("SELECT file FROM files_a").fetchall()) == ["a1.pdf"]

        # Moving a file inside dir_b preserves its unit_ref.
        b1_ref = b.sql("SELECT unit_ref FROM files_b WHERE file = 'b1.pdf'").fetchone()[0]
        (dir_b / "b1.pdf").rename(dir_b / "b1_renamed.pdf")
        s_move_b = b.sync_folder("files_b", dir_b).summary
        assert (s_move_b.added, s_move_b.changed, s_move_b.unchanged, s_move_b.removed) == (0, 0, 2, 0)
        assert b.sql("SELECT unit_ref FROM files_b WHERE file = 'b1_renamed.pdf'").fetchone()[0] == b1_ref

    # Reopen from disk: both collections stay distinct and resync cleanly.
    with laceleaf.open(bdir) as b2_open:
        rev_reopen = _head(b2_open)
        assert b2_open.sync_folder("files_a", dir_a).summary.unchanged == 1
        assert b2_open.sync_folder("files_b", dir_b).summary.unchanged == 2
        assert _head(b2_open) == rev_reopen


def test_concurrent_unprefixed_syncs_of_two_folders_leave_single_winner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Two handles racing to sync two distinct folders into a new collection: the later sync wins, no mixed scope."""
    import laceleaf.sources.files as vf

    dir_a = tmp_path / "dir_a"
    dir_b = tmp_path / "dir_b"
    dir_a.mkdir()
    dir_b.mkdir()
    (dir_a / "a.txt").write_text("A")
    (dir_b / "b.txt").write_text("B")

    with laceleaf.open(tmp_path / "desk", create=True) as b, laceleaf.open(tmp_path / "desk") as w:
        real_ingest = vf._ingest
        fired: list[bool] = []

        def interleave(*args, **kwargs):
            if not fired:
                fired.append(True)
                w.sync_folder("files", dir_b)
            return real_ingest(*args, **kwargs)

        monkeypatch.setattr(vf, "_ingest", interleave)
        s = b.sync_folder("files", dir_a).summary
        assert (s.added, s.removed) == (1, 1)
        assert b.sql("SELECT file FROM files").fetchall() == [("a.txt",)]
        monkeypatch.setattr(vf, "_ingest", real_ingest)
        assert b.sync_folder("files", dir_a).summary.unchanged == 1


def _file_refs(b: laceleaf.Bucket, collection: str = "files") -> dict[str, str]:
    return dict(b.sql(f"SELECT file, unit_ref FROM {collection} ORDER BY file").fetchall())


def test_implicit_retry_reuses_recorded_logical_path_for_outside_subset(tmp_path: Path) -> None:
    """Codex #10312: retrying an outside file subset reuses its recorded logical path unchanged, edited, and after reopen."""
    inbox = tmp_path / "inbox"
    ext_alpha = tmp_path / "external" / "alpha"
    ext_zeta = tmp_path / "external" / "zeta"
    for d in (inbox, ext_alpha, ext_zeta):
        d.mkdir(parents=True)

    initial, a_file, z_file = inbox / "initial.txt", ext_alpha / "a.txt", ext_zeta / "z.txt"
    initial.write_text("initial\n")
    a_file.write_text("alpha v0\n")
    z_file.write_text("zeta v0\n")
    bdir = tmp_path / "bucket"

    with laceleaf.open(bdir, create=True) as b:
        assert b.add_files("files", [initial]).summary.added == 1
        s_batch = b.add_files("files", [a_file, z_file]).summary
        assert (s_batch.added, s_batch.changed, s_batch.unchanged, s_batch.removed) == (2, 0, 0, 0)
        rows = _file_refs(b)
        assert sorted(rows) == ["alpha/a.txt", "initial.txt", "zeta/z.txt"]
        alpha_ref_v0 = rows["alpha/a.txt"]
        assert alpha_ref_v0.endswith(".0")

        # Retrying unchanged external/alpha/a.txt alone must reuse alpha/a.txt with zero churn.
        rev_before = _head(b)
        s_noop = b.add_files("files", [a_file]).summary
        assert (s_noop.added, s_noop.changed, s_noop.unchanged, s_noop.removed) == (0, 0, 1, 0)
        assert _head(b) == rev_before
        assert _file_refs(b) == rows

        # Editing external/alpha/a.txt and retrying alone updates alpha/a.txt in place (same entity, .0 -> .1).
        a_file.write_text("alpha v1\n")
        s_edit = b.add_files("files", [a_file]).summary
        assert (s_edit.added, s_edit.changed, s_edit.unchanged, s_edit.removed) == (0, 1, 0, 0)
        rows_v1 = _file_refs(b)
        assert sorted(rows_v1) == ["alpha/a.txt", "initial.txt", "zeta/z.txt"]
        alpha_ref_v1 = rows_v1["alpha/a.txt"]
        assert alpha_ref_v1.rpartition(".")[0] == alpha_ref_v0.rpartition(".")[0] and alpha_ref_v1.endswith(".1")
        assert b.file_path("files", "alpha/a.txt").read_text() == "alpha v1\n"

    # Reopen from disk: subset retries keep reusing alpha/a.txt both unchanged and edited.
    with laceleaf.open(bdir) as b2:
        rev_reopen = _head(b2)
        s_reopen_noop = b2.add_files("files", [a_file]).summary
        assert (s_reopen_noop.added, s_reopen_noop.changed, s_reopen_noop.unchanged, s_reopen_noop.removed) == (0, 0, 1, 0)
        assert _head(b2) == rev_reopen and _file_refs(b2) == rows_v1

        a_file.write_text("alpha v2\n")
        s_reopen_edit = b2.add_files("files", [a_file]).summary
        assert (s_reopen_edit.added, s_reopen_edit.changed, s_reopen_edit.unchanged, s_reopen_edit.removed) == (0, 1, 0, 0)
        rows_v2 = _file_refs(b2)
        assert sorted(rows_v2) == ["alpha/a.txt", "initial.txt", "zeta/z.txt"]
        alpha_ref_v2 = rows_v2["alpha/a.txt"]
        assert alpha_ref_v2.rpartition(".")[0] == alpha_ref_v0.rpartition(".")[0] and alpha_ref_v2.endswith(".2")
        assert b2.file_path("files", "alpha/a.txt").read_text() == "alpha v2\n"


def test_implicit_mixed_batch_reuses_recorded_and_infers_new_outside_paths(tmp_path: Path) -> None:
    """A mixed batch of recorded and new outside files reuses recorded paths, infers new ones, and guards collisions."""
    dirs = [tmp_path / p for p in ("inbox", "external/alpha", "external/zeta", "external/beta", "external/gamma", "other")]
    for d in dirs:
        d.mkdir(parents=True)
    inbox, ext_alpha, ext_zeta, ext_beta, ext_gamma, other = dirs

    initial, a_file, z_file = inbox / "initial.txt", ext_alpha / "a.txt", ext_zeta / "z.txt"
    b_file, g_file, other_collide = ext_beta / "b.txt", ext_gamma / "g.txt", other / "initial.txt"
    for f, txt in ((initial, "init"), (a_file, "a"), (z_file, "z"), (b_file, "b"), (g_file, "g"), (other_collide, "dup")):
        f.write_text(txt)

    with laceleaf.open(tmp_path / "bucket", create=True) as b:
        b.add_files("files", [initial])
        b.add_files("files", [a_file, z_file])

        # Mix a previously-added outside file with two genuinely new outside files in one call.
        s_mix = b.add_files("files", [a_file, b_file, g_file]).summary
        assert (s_mix.added, s_mix.changed, s_mix.unchanged) == (2, 0, 1)
        assert sorted(_file_refs(b)) == ["alpha/a.txt", "beta/b.txt", "gamma/g.txt", "initial.txt", "zeta/z.txt"]

        # Collision checks still guard new files in a mixed batch atomically.
        rev_before = _head(b)
        with pytest.raises(LaceleafError, match="already exists") as err:
            b.add_files("files", [a_file, other_collide])
        assert err.value.code == "invalid_argument" and _head(b) == rev_before


def test_implicit_retry_ambiguous_alias_does_not_guess_and_synced_source_reuses_scope(tmp_path: Path) -> None:
    """Ambiguous multi-alias sources fall back to normal resolution/collision guard; unambiguous synced files reuse scope."""
    inbox, other, synced_dir = tmp_path / "inbox", tmp_path / "other", tmp_path / "synced_dir"
    for d in (inbox, other, synced_dir):
        d.mkdir()

    inbox_shared = inbox / "shared.txt"
    ambiguous = other / "shared.txt"
    synced_file = synced_dir / "doc.txt"
    inbox_shared.write_text("inbox shared\n")
    ambiguous.write_text("shared\n")
    synced_file.write_text("synced v0\n")

    with laceleaf.open(tmp_path / "bucket", create=True) as b:
        b.add_files("files", [inbox_shared])
        assert b.add_files("files", {"x/shared.txt": ambiguous, "y/shared.txt": ambiguous}).summary.added == 2

        # Same physical file under two logical paths is ambiguous (len > 1): fall back to normal collision guard.
        rev_ambig = _head(b)
        with pytest.raises(LaceleafError, match="already exists") as err:
            b.add_files("files", [ambiguous])
        assert err.value.code == "invalid_argument" and _head(b) == rev_ambig

        # Syncing onto a manual collection is refused cleanly.
        with pytest.raises(LaceleafError, match="manually added") as err_sync:
            b.sync_folder("files", synced_dir, prefix="synced")
        assert err_sync.value.code == "invalid_argument"


@pytest.mark.parametrize("hook_point", ["ingest", "write_files"])
def test_interleaved_manual_add_and_sync_folder_refuses_manual_at_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hook_point: str
) -> None:
    """Codex #11146: manual add_files interleaved with first sync_folder raises invalid_argument without mixing."""
    import laceleaf.sources.files as vf

    folder = tmp_path / "folder"
    folder.mkdir()
    (folder / "one.txt").write_text("synced")
    manual = tmp_path / "extra.txt"
    manual.write_text("manual")

    with laceleaf.open(tmp_path / "bucket", create=True) as b, laceleaf.open(tmp_path / "bucket") as w:
        fired: list[bool] = []
        if hook_point == "ingest":
            original = vf._ingest

            def interleave_ingest(*args, **kwargs):
                if kwargs.get("sync") is None and not fired:
                    fired.append(True)
                    w.sync_folder("files", folder)
                return original(*args, **kwargs)

            monkeypatch.setattr(vf, "_ingest", interleave_ingest)
        else:
            original_wf = b.core.write_files

            def interleave_write(*args, **kwargs):
                if not fired:
                    fired.append(True)
                    w.sync_folder("files", folder)
                return original_wf(*args, **kwargs)

            monkeypatch.setattr(b.core, "write_files", interleave_write)

        with pytest.raises(LaceleafError, match="synced collection") as err:
            b.add_files("files", [manual])
        assert fired
        assert err.value.code == "invalid_argument"
        assert b.sql("SELECT file FROM files ORDER BY file").fetchall() == [("one.txt",)]

        s_resync = b.sync_folder("files", folder).summary
        assert (s_resync.added, s_resync.changed, s_resync.unchanged, s_resync.removed) == (0, 0, 1, 0)
        assert b.sql("SELECT file FROM files ORDER BY file").fetchall() == [("one.txt",)]


@pytest.mark.parametrize("hook_point", ["ingest", "write_files"])
def test_interleaved_sync_folder_and_manual_add_refuses_sync_at_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hook_point: str
) -> None:
    """First sync_folder interleaved with manual add_files raises invalid_argument and preserves the manual file."""
    import laceleaf.sources.files as vf

    folder = tmp_path / "folder"
    folder.mkdir()
    (folder / "one.txt").write_text("synced")
    manual = tmp_path / "extra.txt"
    manual.write_text("manual")

    with laceleaf.open(tmp_path / "bucket", create=True) as b, laceleaf.open(tmp_path / "bucket") as w:
        fired: list[bool] = []
        if hook_point == "ingest":
            original = vf._ingest

            def interleave_ingest(*args, **kwargs):
                if kwargs.get("sync") is not None and not fired:
                    fired.append(True)
                    w.add_files("files", [manual])
                return original(*args, **kwargs)

            monkeypatch.setattr(vf, "_ingest", interleave_ingest)
        else:
            original_wf = b.core.write_files

            def interleave_write(*args, **kwargs):
                if not fired:
                    fired.append(True)
                    w.add_files("files", [manual])
                return original_wf(*args, **kwargs)

            monkeypatch.setattr(b.core, "write_files", interleave_write)

        with pytest.raises(LaceleafError, match="manually added") as err:
            b.sync_folder("files", folder)
        assert fired
        assert err.value.code == "invalid_argument"
        assert b.sql("SELECT file FROM files ORDER BY file").fetchall() == [("extra.txt",)]


@pytest.mark.parametrize("hook_point", ["ingest", "write_files"])
@pytest.mark.parametrize("preexisting", [False, True])
def test_concurrent_manual_add_files_retry_and_keep_both_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hook_point: str, preexisting: bool
) -> None:
    """Concurrent manual add_files calls retry cleanly on descriptor conflict and keep every file."""
    import laceleaf.sources.files as vf

    m0 = tmp_path / "m0.txt"
    m1 = tmp_path / "m1.txt"
    m2 = tmp_path / "m2.txt"
    m0.write_text("zero")
    m1.write_text("one")
    m2.write_text("two")

    with laceleaf.open(tmp_path / "bucket", create=True) as b, laceleaf.open(tmp_path / "bucket") as w:
        if preexisting:
            assert b.add_files("files", [m0]).summary.added == 1

        fired: list[bool] = []
        if hook_point == "ingest":
            original = vf._ingest

            def interleave_ingest(*args, **kwargs):
                if not fired:
                    fired.append(True)
                    assert w.add_files("files", [m2]).summary.added == 1
                return original(*args, **kwargs)

            monkeypatch.setattr(vf, "_ingest", interleave_ingest)
        else:
            original_wf = b.core.write_files

            def interleave_write(*args, **kwargs):
                if not fired:
                    fired.append(True)
                    assert w.add_files("files", [m2]).summary.added == 1
                return original_wf(*args, **kwargs)

            monkeypatch.setattr(b.core, "write_files", interleave_write)

        s1 = b.add_files("files", [m1]).summary
        assert fired
        assert (s1.added, s1.changed, s1.unchanged, s1.removed) == (1, 0, 0, 0)
        assert s1.notices == []
        expected = [("m0.txt",), ("m1.txt",), ("m2.txt",)] if preexisting else [("m1.txt",), ("m2.txt",)]
        assert b.sql("SELECT file FROM files ORDER BY file").fetchall() == expected


def test_concurrent_manual_add_files_collision_rechecks_after_conflict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If a concurrent manual add claims the same implicit logical path from another dir, retry refuses cleanly."""
    import laceleaf.sources.files as vf

    dir1 = tmp_path / "dir1"
    dir2 = tmp_path / "dir2"
    dir1.mkdir()
    dir2.mkdir()
    f1 = dir1 / "dup.txt"
    f2 = dir2 / "dup.txt"
    f1.write_text("from dir1")
    f2.write_text("from dir2")

    with laceleaf.open(tmp_path / "bucket", create=True) as b, laceleaf.open(tmp_path / "bucket") as w:
        fired: list[bool] = []
        original = vf._ingest

        def interleave_ingest(*args, **kwargs):
            if not fired:
                fired.append(True)
                assert w.add_files("files", [f2]).summary.added == 1
            return original(*args, **kwargs)

        monkeypatch.setattr(vf, "_ingest", interleave_ingest)
        with pytest.raises(LaceleafError, match="already exists") as err:
            b.add_files("files", [f1])
        assert fired
        assert err.value.code == "invalid_argument"
        assert b.file_path("files", "dup.txt").read_text() == "from dir2"
