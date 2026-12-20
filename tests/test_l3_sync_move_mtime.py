"""Tests for Wave 1 Lane L3: 1-to-1 same-scope sha256 move detection (A2) and stat-cache sync fast path (A12)."""
from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any

import pytest
from conftest import make_pdf

import laceleaf
from laceleaf.errors import LaceleafError
from laceleaf.media import blobs


def _install_hash_spy(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    """Count every full-file SHA-256 pass across sha256_file, copy_and_hash, and stage_if_changed."""
    hash_calls: list[Path] = []
    real_sha256 = blobs.sha256_file
    real_copy = blobs.copy_and_hash
    real_stage = blobs.stage_if_changed

    def spy_sha256(path: str | Path) -> str:
        hash_calls.append(Path(path))
        return real_sha256(path)

    def spy_copy(src: str | Path, dst: str | Path) -> str:
        hash_calls.append(Path(src))
        return real_copy(src, dst)

    def spy_stage(
        src: str | Path,
        stage_factory: Any,
        old_sha: str,
        *,
        old_blob: Path | None = None,
    ) -> tuple[str, Path] | None:
        hash_calls.append(Path(src))
        return real_stage(src, stage_factory, old_sha, old_blob=old_blob)

    monkeypatch.setattr(blobs, "sha256_file", spy_sha256)
    monkeypatch.setattr(blobs, "copy_and_hash", spy_copy)
    monkeypatch.setattr(blobs, "stage_if_changed", spy_stage)
    return hash_calls


def test_sync_folder_move_ambiguous_identical_copies_falls_back_to_remove_add(tmp_path: Path) -> None:
    folder = tmp_path / "dup_docs"
    folder.mkdir()
    payload = b"identical duplicate content\n"
    (folder / "a.txt").write_bytes(payload)
    (folder / "b.txt").write_bytes(payload)

    @laceleaf.tool(columns={"n": int})
    def size_tool(f: laceleaf.File) -> dict[str, Any]:
        return {"n": len(f.text()), "cite": f.cite()}

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.sync_folder("files", folder)
        b.run(size_tool, over="files", into="sizes")
        refs_ab = dict(b.sql("SELECT file, unit_ref FROM files").fetchall())
        cite_a = b.sql("SELECT cite FROM sizes WHERE file = 'a.txt'").fetchone()[0]

        # 2 removed + 2 added with identical sha256 -> ambiguous, must NOT guess.
        shutil.move(str(folder / "a.txt"), str(folder / "x.txt"))
        shutil.move(str(folder / "b.txt"), str(folder / "y.txt"))
        s1 = b.sync_folder("files", folder).summary
        assert (s1.added, s1.changed, s1.unchanged, s1.removed) == (2, 0, 0, 2)
        refs_xy = dict(b.sql("SELECT file, unit_ref FROM files").fetchall())
        assert set(refs_xy.values()).isdisjoint(set(refs_ab.values()))
        with pytest.raises(LaceleafError) as exc_info:
            b.read(cite_a)
        assert exc_info.value.code == "gone"

        # 2 removed + 1 added with identical sha256 -> ambiguous, must NOT pair.
        (folder / "x.txt").unlink()
        (folder / "y.txt").unlink()
        (folder / "z.txt").write_bytes(payload)
        s2 = b.sync_folder("files", folder).summary
        assert (s2.added, s2.changed, s2.unchanged, s2.removed) == (1, 0, 0, 2)
        ref_z = b.sql("SELECT unit_ref FROM files WHERE file = 'z.txt'").fetchone()[0]
        assert ref_z not in refs_xy.values()

        # 1 removed + 2 added with identical sha256 -> ambiguous, must NOT pair.
        (folder / "z.txt").unlink()
        (folder / "p.txt").write_bytes(payload)
        (folder / "q.txt").write_bytes(payload)
        s3 = b.sync_folder("files", folder).summary
        assert (s3.added, s3.changed, s3.unchanged, s3.removed) == (2, 0, 0, 1)
        refs_pq = dict(b.sql("SELECT file, unit_ref FROM files").fetchall())
        assert ref_z not in refs_pq.values()

        # When p.txt stays put and ONLY q.txt moves to r.txt, the removed/added pair is 1-to-1 -> preserves q.txt ref.
        shutil.move(str(folder / "q.txt"), str(folder / "r.txt"))
        s4 = b.sync_folder("files", folder).summary
        assert (s4.added, s4.changed, s4.unchanged, s4.removed) == (0, 0, 2, 0)
        refs_pr = dict(b.sql("SELECT file, unit_ref FROM files").fetchall())
        assert refs_pr == {"p.txt": refs_pq["p.txt"], "r.txt": refs_pq["q.txt"]}


def test_sync_folder_move_does_not_pair_across_collections_or_when_bytes_changed(tmp_path: Path) -> None:
    dir_a = tmp_path / "alpha"
    dir_b = tmp_path / "beta"
    dir_a.mkdir()
    dir_b.mkdir()
    (dir_a / "f.txt").write_text("cross-collection payload\n", encoding="utf-8")
    (dir_a / "g.txt").write_text("original bytes\n", encoding="utf-8")

    @laceleaf.tool(columns={"n": int})
    def measure(f: laceleaf.File) -> dict[str, Any]:
        return {"n": len(f.text()), "cite": f.cite()}

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.sync_folder("alpha_files", dir_a, prefix="alpha")
        b.sync_folder("beta_files", dir_b, prefix="beta")
        b.run(measure, over="alpha_files", into="m")
        ref_f = b.sql("SELECT unit_ref FROM alpha_files WHERE file = 'alpha/f.txt'").fetchone()[0]
        ref_g = b.sql("SELECT unit_ref FROM alpha_files WHERE file = 'alpha/g.txt'").fetchone()[0]
        cite_f = b.sql("SELECT cite FROM m WHERE file = 'alpha/f.txt'").fetchone()[0]
        cite_g = b.sql("SELECT cite FROM m WHERE file = 'alpha/g.txt'").fetchone()[0]

        # 1. Moving across collections (alpha_files -> beta_files) must NOT pair.
        shutil.move(str(dir_a / "f.txt"), str(dir_b / "f.txt"))
        sa = b.sync_folder("alpha_files", dir_a, prefix="alpha").summary
        sb = b.sync_folder("beta_files", dir_b, prefix="beta").summary
        assert (sa.added, sa.removed) == (0, 1)
        assert (sb.added, sb.removed) == (1, 0)
        ref_f_beta = b.sql("SELECT unit_ref FROM beta_files WHERE file = 'beta/f.txt'").fetchone()[0]
        assert ref_f_beta != ref_f
        with pytest.raises(LaceleafError) as exc_f:
            b.read(cite_f)
        assert exc_f.value.code == "gone"

        # 2. Moving AND editing bytes within the same collection must NOT pair.
        (dir_a / "g.txt").unlink()
        (dir_a / "sub").mkdir()
        (dir_a / "sub" / "g.txt").write_text("modified bytes!\n", encoding="utf-8")
        sg = b.sync_folder("alpha_files", dir_a, prefix="alpha").summary
        assert (sg.added, sg.changed, sg.removed) == (1, 0, 1)
        ref_g_new = b.sql("SELECT unit_ref FROM alpha_files WHERE file = 'alpha/sub/g.txt'").fetchone()[0]
        assert ref_g_new != ref_g
        with pytest.raises(LaceleafError) as exc_g:
            b.read(cite_g)
        assert exc_g.value.code == "gone"

        # 3. Same-folder move with identical bytes under explicit prefix="alpha" DOES preserve unit_ref and scope.
        shutil.move(str(dir_a / "sub" / "g.txt"), str(dir_a / "g_moved.txt"))
        sm = b.sync_folder("alpha_files", dir_a, prefix="alpha").summary
        assert (sm.added, sm.changed, sm.unchanged, sm.removed) == (0, 0, 1, 0)
        row = b.sql("SELECT unit_ref, file, scope FROM alpha_files WHERE file = 'alpha/g_moved.txt'").fetchone()
        assert row == (ref_g_new, "alpha/g_moved.txt", "alpha")


def _stat_cache(b: laceleaf.Bucket, collection: str) -> dict[str, list[int]]:
    with b.catalog.read() as rev:
        desc = rev.relations[f"_files__{collection}"]
        assert "stat_cache" not in desc.meta
        meta_rel = f"_file_meta__{collection}"
        if meta_rel not in rev.relations:
            return {}
    rows = b.core.query_rows(f'SELECT path, stat_size, stat_mtime_ns, stat_ino FROM "{meta_rel}"')
    return {
        str(r["path"]): [int(r["stat_size"]), int(r["stat_mtime_ns"]), int(r["stat_ino"])]
        for r in rows
        if r["stat_size"] is not None and r["stat_mtime_ns"] is not None and r["stat_ino"] is not None
    }


def test_sync_folder_stat_cache_skips_rehashing_with_zero_manifest_churn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "watched"
    folder.mkdir()
    (folder / "a.txt").write_text("alpha\n", encoding="utf-8")
    (folder / "b.txt").write_text("beta\n", encoding="utf-8")

    bdir = tmp_path / "b"
    with laceleaf.open(bdir, create=True) as b:
        b.sync_folder("files", folder)
        sc = _stat_cache(b, "files")
        assert set(sc) == {"a.txt", "b.txt"}

        hash_calls = _install_hash_spy(monkeypatch)
        v_before = b.catalog.head_revision()

        # Unchanged re-sync hits stat_cache: 0 full-file hash calls and 0 catalog revision churn.
        s = b.sync_folder("files", folder).summary
        assert (s.added, s.changed, s.unchanged, s.removed) == (0, 0, 2, 0)
        assert hash_calls == []
        assert b.catalog.head_revision() == v_before

        # Moving a.txt -> sub/a.txt updates stat_cache cleanly (removes old key, adds new key).
        (folder / "sub").mkdir()
        shutil.move(str(folder / "a.txt"), str(folder / "sub" / "a.txt"))
        b.sync_folder("files", folder)
        assert set(_stat_cache(b, "files")) == {"sub/a.txt", "b.txt"}

        # Subsequent unchanged re-sync after move also makes 0 hash calls and 0 catalog revision churn.
        hash_calls.clear()
        v_after_move = b.catalog.head_revision()
        s_after = b.sync_folder("files", folder).summary
        assert (s_after.added, s_after.changed, s_after.unchanged, s_after.removed) == (0, 0, 2, 0)
        assert hash_calls == []
        assert b.catalog.head_revision() == v_after_move

        # Removing sub/a.txt via sync and dropping b.txt via drop_files clean up stat_cache.
        (folder / "sub" / "a.txt").unlink()
        b.sync_folder("files", folder)
        assert set(_stat_cache(b, "files")) == {"b.txt"}

        b.drop_files("files", ["b.txt"])
        assert _stat_cache(b, "files") == {}


def test_sync_folder_move_updates_saved_layer_file_column_and_joins(tmp_path: Path) -> None:  # noqa: PLR0915
    """Blocker 1 regression: saved file/page/downstream layers resolve renamed `file` live and invalidate $mat."""
    folder = tmp_path / "docs_dir"
    folder.mkdir()
    (folder / "a.txt").write_text("alpha body\n", encoding="utf-8")
    make_pdf(folder / "doc.pdf", ["Page one", "Page two"])

    tag_calls: list[str] = []
    page_calls: list[str] = []
    hop2_calls: list[str] = []

    @laceleaf.tool(columns={"tag": str})
    def tag_const(f: laceleaf.File) -> dict[str, Any]:
        tag_calls.append(f.ref)
        cite = f.cite(page=1) if f.page_count else f.cite()
        return {"tag": f"kind:{f.kind}", "cite": cite}

    @laceleaf.tool(columns={"first": str})
    def first_word(p: laceleaf.Page) -> dict[str, Any]:
        page_calls.append(p.ref)
        word = p.text().split()[0]
        return {"first": word, "cite": p.cite(word)}

    @laceleaf.tool(columns={"upper_tag": str})
    def shout_tag(row: laceleaf.Row) -> dict[str, Any]:
        hop2_calls.append(row.ref)
        return {"upper_tag": str(row["tag"]).upper(), "cite": row.cite(field="tag")}

    bdir = tmp_path / "b"
    with laceleaf.open(bdir, create=True) as b:
        b.sync_folder("docs", folder)
        b.run(tag_const, over="docs", into="tags")
        b.run(first_word, over=b.pages("docs"), into="paged")
        b.run(shout_tag, over="tags", into="tags2")

        # Warm views / $mat caches before renaming.
        assert sorted(r[0] for r in b.sql("SELECT file FROM tags").fetchall()) == ["a.txt", "doc.pdf"]
        assert sorted(r[0] for r in b.sql("SELECT DISTINCT file FROM paged").fetchall()) == ["doc.pdf"]
        assert sorted(r[0] for r in b.sql("SELECT file FROM tags2").fetchall()) == ["a.txt", "doc.pdf"]
        old_tag_cite = b.sql("SELECT cite FROM tags WHERE file = 'a.txt'").fetchone()[0]
        old_page_cite = b.sql("SELECT cite FROM paged WHERE file = 'doc.pdf' AND page = 1").fetchone()[0]
        refs_before = dict(b.sql("SELECT file, unit_ref FROM docs").fetchall())

        # Rename both files inside the same synced folder.
        shutil.move(str(folder / "a.txt"), str(folder / "b.txt"))
        (folder / "sub").mkdir()
        shutil.move(str(folder / "doc.pdf"), str(folder / "sub" / "doc.pdf"))
        s = b.sync_folder("docs", folder).summary
        assert (s.added, s.changed, s.unchanged, s.removed) == (0, 0, 2, 0)

        # Same-session queries (with $mat invalidation) must reflect new filenames across all layers and joins.
        assert sorted(r[0] for r in b.sql("SELECT file FROM docs").fetchall()) == ["b.txt", "sub/doc.pdf"]
        assert sorted(r[0] for r in b.sql("SELECT file FROM tags").fetchall()) == ["b.txt", "sub/doc.pdf"]
        assert sorted(r[0] for r in b.sql("SELECT DISTINCT file FROM paged").fetchall()) == ["sub/doc.pdf"]
        assert sorted(r[0] for r in b.sql("SELECT file FROM tags2").fetchall()) == ["b.txt", "sub/doc.pdf"]
        joined_tags = b.sql("SELECT d.file, t.tag FROM docs d JOIN tags t USING (file) ORDER BY d.file").fetchall()
        assert joined_tags == [("b.txt", "kind:text"), ("sub/doc.pdf", "kind:pdf")]
        joined_pages = b.sql(
            "SELECT d.file, p.page, p.first FROM docs d JOIN paged p USING (file) ORDER BY p.page"
        ).fetchall()
        assert joined_pages == [("sub/doc.pdf", 1, "Page"), ("sub/doc.pdf", 2, "Page")]
        joined_hop2 = b.sql(
            "SELECT d.file, t2.upper_tag FROM docs d JOIN tags2 t2 USING (file) ORDER BY d.file"
        ).fetchall()
        assert joined_hop2 == [("b.txt", "KIND:TEXT"), ("sub/doc.pdf", "KIND:PDF")]

        # unit_refs preserved, citations readable, and 0 downstream reruns.
        refs_after = dict(b.sql("SELECT file, unit_ref FROM docs").fetchall())
        assert refs_after == {"b.txt": refs_before["a.txt"], "sub/doc.pdf": refs_before["doc.pdf"]}
        assert b.read(old_tag_cite).unit_ref == refs_before["a.txt"]
        assert b.read(old_page_cite).quote == "Page"
        tag_calls.clear()
        page_calls.clear()
        hop2_calls.clear()
        assert b.plan(tag_const, over="docs", into="tags").to_run == 0
        assert b.plan(first_word, over=b.pages("docs"), into="paged").to_run == 0
        assert b.plan(shout_tag, over="tags", into="tags2").to_run == 0
        b.run(tag_const, over="docs", into="tags")
        b.run(first_word, over=b.pages("docs"), into="paged")
        b.run(shout_tag, over="tags", into="tags2")
        assert tag_calls == [] and page_calls == [] and hop2_calls == []

    # Reopening the bucket from disk must also resolve the renamed filenames across all layers and joins.
    with laceleaf.open(bdir) as b2:
        assert sorted(r[0] for r in b2.sql("SELECT file FROM tags").fetchall()) == ["b.txt", "sub/doc.pdf"]
        assert sorted(r[0] for r in b2.sql("SELECT DISTINCT file FROM paged").fetchall()) == ["sub/doc.pdf"]
        assert sorted(r[0] for r in b2.sql("SELECT file FROM tags2").fetchall()) == ["b.txt", "sub/doc.pdf"]
        assert b2.sql("SELECT d.file, t.tag FROM docs d JOIN tags t USING (file) ORDER BY d.file").fetchall() == [
            ("b.txt", "kind:text"),
            ("sub/doc.pdf", "kind:pdf"),
        ]
        assert b2.sql("SELECT d.file, p.page FROM docs d JOIN paged p USING (file) ORDER BY p.page").fetchall() == [
            ("sub/doc.pdf", 1),
            ("sub/doc.pdf", 2),
        ]
        assert b2.read(old_page_cite).quote == "Page"


def test_sync_folder_touch_persists_stat_cache_and_detects_restored_pretouch_edit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Blocker 2 regression: touching a file updates stat_cache once and prevents stale pre-touch cache hits."""
    folder = tmp_path / "touched"
    folder.mkdir()
    fpath = folder / "f.txt"
    fpath.write_bytes(b"abc")
    st0 = os.stat(fpath)

    bdir = tmp_path / "b"
    with laceleaf.open(bdir, create=True) as b:
        b.sync_folder("files", folder)

        hash_calls = _install_hash_spy(monkeypatch)

        # Touch f.txt (advance mtime_ns without changing content bytes).
        touched_mtime_ns = st0.st_mtime_ns + 5_000_000_000
        os.utime(fpath, ns=(st0.st_atime_ns, touched_mtime_ns))

        # Sync 1 after touch: hashes once and persists updated stat_cache without bumping changed/next_id/parts.
        s1 = b.sync_folder("files", folder).summary
        assert (s1.added, s1.changed, s1.unchanged, s1.removed) == (0, 0, 1, 0)
        assert len(hash_calls) == 1

        # Syncs 2 and 3 after touch: 0 sha256_file calls and 0 manifest churn.
        v_settled = b.catalog.head_revision()
        for _ in range(2):
            hash_calls.clear()
            sn = b.sync_folder("files", folder).summary
            assert (sn.added, sn.changed, sn.unchanged, sn.removed) == (0, 0, 1, 0)
            assert hash_calls == []
            assert b.catalog.head_revision() == v_settled

        # Rewrite abc -> xyz in place AND restore the original pre-touch timestamp st0:
        # must NOT match the persisted touched signature -> re-hashes and detects the edit!
        hash_calls.clear()
        with open(fpath, "r+b") as fh:
            fh.write(b"xyz")
        os.utime(fpath, ns=(st0.st_atime_ns, st0.st_mtime_ns))
        st_reverted = os.stat(fpath)
        assert (st_reverted.st_size, st_reverted.st_mtime_ns, st_reverted.st_ino) == (
            st0.st_size,
            st0.st_mtime_ns,
            st0.st_ino,
        )

        s4 = b.sync_folder("files", folder).summary
        assert (s4.added, s4.changed, s4.unchanged, s4.removed) == (0, 1, 0, 0)
        assert len(hash_calls) == 1
        assert b.sql("SELECT unit_ref FROM files WHERE file = 'f.txt'").fetchone()[0].endswith(".1")


def test_sync_folder_misses_a_same_size_in_place_edit_with_its_mtime_restored(tmp_path: Path) -> None:
    """The stat cache trusts (size, mtime_ns, inode): an edit that keeps all three is not seen, by design."""
    folder = tmp_path / "watched"
    folder.mkdir()
    doc = folder / "doc.txt"
    doc.write_bytes(b"XXXX")
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.sync_folder("files", folder)
        before = os.stat(doc)
        with open(doc, "r+b") as fh:
            fh.write(b"YYYY")
        os.utime(doc, ns=(before.st_atime_ns, before.st_mtime_ns))
        after = os.stat(doc)
        assert (after.st_size, after.st_mtime_ns, after.st_ino) == (before.st_size, before.st_mtime_ns, before.st_ino)
        summary = b.sync_folder("files", folder).summary
        assert (summary.changed, summary.unchanged) == (0, 1)
