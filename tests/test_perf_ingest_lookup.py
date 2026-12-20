"""Focused tests for Perf #15a (lookup file-level memo) and Perf #13 (single-pass hashing + batch blob fsync)."""
from __future__ import annotations

import hashlib
import os
import shutil
import threading
from pathlib import Path
from typing import Any

import pytest
from conftest import make_pdf
from read_spy import spy_reads

import laceleaf
from laceleaf import citations
from laceleaf.core import bind as core_bind
from laceleaf.errors import LaceleafError
from laceleaf.media import blobs
from laceleaf.media import byte_facts as cache
from laceleaf.sources import files as file_sources
from laceleaf.storage.refs import page_ref
from laceleaf.storage.shards import objects


def _install_all_hash_spies(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, Path]]:
    """Record every full-file hash pass across sha256_file, copy_and_hash, and stage_if_changed."""
    calls: list[tuple[str, Path]] = []
    real_sha256 = blobs.sha256_file
    real_copy = blobs.copy_and_hash
    real_stage = blobs.stage_if_changed

    def spy_sha256(path: str | Path) -> str:
        calls.append(("sha256_file", Path(path)))
        return real_sha256(path)

    def spy_copy(src: str | Path, dst: str | Path) -> str:
        calls.append(("copy_and_hash", Path(src)))
        return real_copy(src, dst)

    def spy_stage(
        src: str | Path,
        stage_factory: Any,
        old_sha: str,
        *,
        old_blob: Path | None = None,
    ) -> tuple[str, Path] | None:
        calls.append(("stage_if_changed", Path(src)))
        return real_stage(src, stage_factory, old_sha, old_blob=old_blob)

    monkeypatch.setattr(blobs, "sha256_file", spy_sha256)
    monkeypatch.setattr(blobs, "copy_and_hash", spy_copy)
    monkeypatch.setattr(blobs, "stage_if_changed", spy_stage)
    return calls


def _assert_all_gone(b: laceleaf.Bucket, refs: list[str]) -> None:
    for ref in refs:
        with pytest.raises(LaceleafError) as exc:
            b.read(ref)
        assert exc.value.code == "gone"


def test_lookup_50_pages_hits_duckdb_once_and_preserves_errors_made_and_dead_checks(
    b: laceleaf.Bucket, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf = make_pdf(tmp_path / "fifty.pdf", [f"Page {i}" for i in range(1, 51)])
    b.add_files("docs", [pdf])
    file_ref = str(b.sql("SELECT unit_ref FROM docs").fetchone()[0])

    # Create a made multi-page PDF document from a layer result.
    @laceleaf.tool(columns={"doc": laceleaf.Document})
    def split_doc(f: laceleaf.File) -> dict[str, Any]:
        return {"doc": f.pages(1, 10)}

    b.run(split_doc, over="docs", into="excerpts", strict=True)
    made_file_ref = str(b.sql('SELECT unit_ref FROM "excerpts.doc"').fetchone()[0])

    counts = {"cursor": 0, "bind": 0}
    real_read_cursor, real_bind = b.core._read_cursor, core_bind.bind_connection

    def counting_cursor(*args: Any, **kwargs: Any) -> Any:
        counts["cursor"] += 1
        return real_read_cursor(*args, **kwargs)

    def counting_bind(*args: Any, **kwargs: Any) -> Any:
        counts["bind"] += 1
        return real_bind(*args, **kwargs)

    monkeypatch.setattr(b.core, "_read_cursor", counting_cursor)
    monkeypatch.setattr(core_bind, "bind_connection", counting_bind)

    # 1. Batch-reading all 50 pages + invalid out-of-range pages uses 1 cursor / <= 1 DuckDB bind.
    valid_refs = [f"unit:{page_ref(file_ref, p)}" for p in range(1, 51)]
    invalid_refs = [
        f"unit:{page_ref(file_ref, 51)}",
        f"unit:{page_ref(file_ref, 999)}",
        f"unit:{file_ref.replace('.0', 'p0.0')}",
    ]
    resolved = citations.read_many(b.core, [*valid_refs, *invalid_refs], ignore_errors=True)
    assert len(resolved) == 50 and all(r not in resolved for r in invalid_refs)
    assert all(
        resolved[ref].unit_ref == page_ref(file_ref, p) and resolved[ref].quote == f"Page {p}"
        for p, ref in enumerate(valid_refs, start=1)
    )
    assert counts["cursor"] == 1 and counts["bind"] <= 1
    _assert_all_gone(b, invalid_refs)

    # 2. Made-file page lookups resolve pages 1..10 in 1 cursor and reject page 11.
    counts["cursor"] = counts["bind"] = 0
    made_valid = [f"unit:{page_ref(made_file_ref, p)}" for p in range(1, 11)]
    made_oob = f"unit:{page_ref(made_file_ref, 11)}"
    made_resolved = citations.read_many(b.core, [*made_valid, made_oob], ignore_errors=True)
    assert len(made_resolved) == 10 and made_oob not in made_resolved
    assert all(
        made_resolved[ref].unit_ref == page_ref(made_file_ref, p) and made_resolved[ref].quote == f"Page {p}"
        for p, ref in enumerate(made_valid, start=1)
    )
    assert counts["cursor"] == 1 and counts["bind"] == 0

    # 3. Dead/replaced file lookups fail with gone across all pages in 1 cursor.
    make_pdf(pdf, ["Replacement single page"])
    b.add_files("docs", [pdf])
    counts["cursor"] = 0
    dead_refs = [f"unit:{page_ref(file_ref, p)}" for p in range(1, 11)]
    assert citations.read_many(b.core, dead_refs, ignore_errors=True) == {}
    assert counts["cursor"] == 1
    _assert_all_gone(b, [dead_refs[0]])

    # Made document from stale source result is no longer live after source replacement + rerun.
    make_pdf(pdf, [f"Replacement page {i}" for i in range(1, 12)])
    b.add_files("docs", [pdf])
    b.run(split_doc, over="docs", into="excerpts", strict=True)
    counts["cursor"] = 0
    dead_made_refs = [f"unit:{page_ref(made_file_ref, p)}" for p in range(1, 6)]
    assert citations.read_many(b.core, dead_made_refs, ignore_errors=True) == {}
    assert counts["cursor"] == 1
    _assert_all_gone(b, [dead_made_refs[0]])


def test_lookup_text_file_chunks_reads_blob_once(
    b: laceleaf.Bucket, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    txt = tmp_path / "story.txt"
    txt.write_text("0123456789" * 20, encoding="utf-8")
    b.add_files("notes", [txt])
    file_ref = str(b.sql("SELECT unit_ref FROM notes").fetchone()[0])

    cache.BYTE_FACTS.clear()
    decode_calls = 0
    real_decode = cache.decode_text_bytes

    def counting_decode(data: bytes) -> str:
        nonlocal decode_calls
        decode_calls += 1
        return real_decode(data)

    monkeypatch.setattr(cache, "decode_text_bytes", counting_decode)

    # Chunking, citing all 20 slices, batch-reading them, and rejecting an out-of-bounds span decode the blob once.
    chunks = b.chunks("notes", chars=10).rows()
    assert len(chunks) == 20
    cites = [b.cite(file_ref, start=start, end=start + 10) for start in range(0, 200, 10)]
    resolved = citations.read_many(b.core, [c.ref for c in cites])
    assert len(resolved) == 20
    for c in cites:
        assert resolved[c.ref].unit_ref == file_ref
        assert resolved[c.ref].quote == "0123456789"

    with pytest.raises(LaceleafError) as exc_oob:
        b.cite(file_ref, start=195, end=205)
    assert exc_oob.value.code == "citation_mismatch"
    assert decode_calls == 1


def test_update_existing_files_hashes_once_per_file_with_full_parity(
    b: laceleaf.Bucket, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "corpus"
    folder.mkdir()

    # Mix of small and >1 MiB files to exercise copy_and_hash AND stage_if_changed (both fast and streaming paths).
    prefix_1_5m = b"P" * 1_500_000
    initial_payloads = {
        "small_same.txt": b"aaaa",
        "small_diff.txt": b"short",
        "big_early.bin": b"A" * 2_000_000,
        "big_late.bin": prefix_1_5m + b"T" * 500_000,
        "big_unchanged.bin": b"U" * 2_000_000,
        "dup_a.txt": b"identical-v1",
        "dup_b.txt": b"identical-v1",
    }
    initial_files: list[Path] = []
    for name, body in initial_payloads.items():
        path = folder / name
        path.write_bytes(body)
        initial_files.append(path)

    b.add_files("docs", initial_files)
    calls = _install_all_hash_spies(monkeypatch)
    stage_allocs: list[Path] = []
    real_hash_and_stage = file_sources._hash_and_stage

    def spy_hash_and_stage(
        path: Path,
        logical: str,
        old: Any,
        old_bytes: int | None,
        blobs_dir: Path,
        alloc_stage: Any,
        **kwargs: Any,
    ) -> Any:
        def counting_alloc() -> Path:
            p = alloc_stage()
            stage_allocs.append(p)
            return p

        return real_hash_and_stage(path, logical, old, old_bytes, blobs_dir, counting_alloc, **kwargs)

    monkeypatch.setattr(file_sources, "_hash_and_stage", spy_hash_and_stage)

    def _leftover_stages() -> list[Path]:
        return [p for p in objects(b.path / "blobs") if p.name.startswith(".stage-")]

    # 1. Re-adding all 7 unchanged files hashes each once and stages zero files (even >1 MiB files).
    s_unchanged = b.add_files("docs", initial_files).summary
    assert (s_unchanged.added, s_unchanged.changed, s_unchanged.unchanged) == (0, 0, 7)
    assert len(calls) == 7
    assert stage_allocs == []
    assert _leftover_stages() == []

    # 2. Updating 6 files (small/big, same/diff size, early/late diff, plus dedup) hashes each file ONCE.
    calls.clear()
    stage_allocs.clear()
    updates = {
        "small_same.txt": b"bbbb",
        "small_diff.txt": b"longer-replacement-body",
        "big_early.bin": b"B" * 2_000_000,
        "big_late.bin": prefix_1_5m + b"X" * 500_000,
        "dup_a.txt": b"identical-v2-shared",
        "dup_b.txt": b"identical-v2-shared",
    }
    for name, body in updates.items():
        (folder / name).write_bytes(body)

    s_changed = b.add_files("docs", initial_files).summary
    assert (s_changed.added, s_changed.changed, s_changed.unchanged) == (0, 6, 1)
    assert len(calls) == 7, f"expected 1 hash pass per file (7 total), got {len(calls)}: {calls}"
    assert all(kind != "sha256_file" for kind, _ in calls)
    assert len(stage_allocs) == 6
    assert _leftover_stages() == []

    stored = {
        file: (sha, size, blob)
        for file, sha, size, blob in b.sql("SELECT file, sha256, bytes, blob FROM docs").fetchall()
    }
    for path in initial_files:
        expected_bytes = path.read_bytes()
        sha, size, blob = stored[path.name]
        assert sha == hashlib.sha256(expected_bytes).hexdigest()
        assert size == len(expected_bytes)
        assert (b.path / "blobs" / blob).read_bytes() == expected_bytes
    assert stored["dup_a.txt"][2] == stored["dup_b.txt"][2]


def test_sync_folder_move_hashes_only_moved_destination_once(
    b: laceleaf.Bucket, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sync_dir = tmp_path / "synced"
    sync_dir.mkdir()
    (sync_dir / "keep.txt").write_bytes(b"keep-body")
    (sync_dir / "move_me.txt").write_bytes(b"movable-content")
    b.sync_folder("synced", sync_dir)
    moved_ref_before = str(b.sql("SELECT unit_ref FROM synced WHERE file = 'move_me.txt'").fetchone()[0])

    calls = _install_all_hash_spies(monkeypatch)
    (sync_dir / "sub").mkdir()
    shutil.move(str(sync_dir / "move_me.txt"), str(sync_dir / "sub" / "move_me.txt"))
    s_move = b.sync_folder("synced", sync_dir).summary
    assert (s_move.added, s_move.changed, s_move.unchanged, s_move.removed) == (0, 0, 2, 0)
    assert len(calls) == 1  # only the newly appearing destination path was hashed; keep.txt hit stat_cache
    moved_ref_after = str(b.sql("SELECT unit_ref FROM synced WHERE file = 'sub/move_me.txt'").fetchone()[0])
    assert moved_ref_after == moved_ref_before


def test_stage_if_changed_handles_missing_old_blob_fallback(tmp_path: Path) -> None:
    src = tmp_path / "big.bin"
    payload = b"Z" * 1_500_000
    src.write_bytes(payload)
    real_sha = hashlib.sha256(payload).hexdigest()
    missing_blob = tmp_path / "does_not_exist.bin"

    staged_created: list[Path] = []

    def alloc() -> Path:
        p = tmp_path / f"stage_{len(staged_created)}.bin"
        staged_created.append(p)
        return p

    # Unchanged file with missing old_blob returns None and removes any temp file.
    assert blobs.stage_if_changed(src, alloc, real_sha, old_blob=missing_blob) is None
    assert all(not p.exists() for p in staged_created)

    # Changed file with missing old_blob returns exact (sha, staged_path) with matching bytes.
    res = blobs.stage_if_changed(src, alloc, "0" * 64, old_blob=missing_blob)
    assert res is not None
    got_sha, got_path = res
    assert got_sha == real_sha
    assert got_path.read_bytes() == payload


def _blob_file_for_fd(fd: int, blobs_dir: Path) -> Path | None:
    """Portably identify whether `fd` refers to a regular file inside `blobs_dir` via (st_dev, st_ino)."""
    import stat

    try:
        fd_st = os.fstat(fd)
    except OSError:
        return None
    if not stat.S_ISREG(fd_st.st_mode) or not blobs_dir.exists():
        return None
    target_id = (fd_st.st_dev, fd_st.st_ino)
    for entry in objects(blobs_dir):
        try:
            st = entry.stat()
        except OSError:
            continue
        if (st.st_dev, st.st_ino) == target_id:
            return entry
    return None


def _spy_commit_sync_order(
    bucket: laceleaf.Bucket, monkeypatch: pytest.MonkeyPatch
) -> list[tuple[str, str]]:
    """Record blob file fsync(), blobs _fsync_dir(), and catalog write_files() commit events in order."""
    events: list[tuple[str, str]] = []
    lock = threading.Lock()
    blobs_dir = (bucket.path / "blobs").resolve()
    real_fsync = os.fsync
    real_fsync_dir = blobs._fsync_dir
    real_write_files = bucket.core.write_files

    def spy_fsync(fd: int) -> None:
        p = _blob_file_for_fd(fd, blobs_dir)
        real_fsync(fd)
        if p is not None:
            with lock:
                events.append(("blob_durable", p.name))

    def spy_fsync_dir(directory: Path) -> None:
        real_fsync_dir(directory)
        if directory.resolve() == blobs_dir:
            with lock:
                events.append(("blobs_dir", directory.name))

    def spy_write_files(name: str, *args: Any, **kwargs: Any) -> Any:
        with lock:
            events.append(("commit", name))
        return real_write_files(name, *args, **kwargs)

    monkeypatch.setattr(os, "fsync", spy_fsync)
    monkeypatch.setattr(blobs, "_fsync_dir", spy_fsync_dir)
    monkeypatch.setattr(bucket.core, "write_files", spy_write_files)
    return events


def _assert_blob_sync_before_commit(events: list[tuple[str, str]], expected_blobs: int) -> None:
    blob_indices = [idx for idx, (kind, _) in enumerate(events) if kind == "blob_durable"]
    blob_names = [events[idx][1] for idx in blob_indices]
    dir_indices = [idx for idx, (kind, _) in enumerate(events) if kind == "blobs_dir"]
    commit_indices = [idx for idx, (kind, _) in enumerate(events) if kind == "commit"]

    assert len(blob_names) == expected_blobs
    assert len(set(blob_names)) == expected_blobs
    assert len(commit_indices) == 1
    if expected_blobs == 0:
        assert dir_indices == []
    else:
        assert len(dir_indices) == 1
        assert max(blob_indices) < max(dir_indices) < commit_indices[0]


def test_batch_blob_fsync_durability_order(
    b: laceleaf.Bucket, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = []
    for i in range(12):
        p = tmp_path / f"f_{i:02d}.txt"
        # Include 2 duplicate pairs so only 10 unique blobs are newly placed.
        p.write_bytes(f"shared-body-{i % 10}\n".encode())
        files.append(p)

    events = _spy_commit_sync_order(b, monkeypatch)
    assert b.add_files("batch", files).summary.added == 12
    _assert_blob_sync_before_commit(events, expected_blobs=10)


def test_batch_blob_fsync_error_leaves_manifest_unchanged_and_cleans_stage(
    b: laceleaf.Bucket, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seed = tmp_path / "seed.txt"
    seed.write_text("seed\n", encoding="utf-8")
    b.add_files("batch", [seed])

    more = []
    for i in range(6):
        p = tmp_path / f"err_{i:02d}.txt"
        p.write_text(f"unique-error-payload-{i}\n", encoding="utf-8")
        more.append(p)

    rev_before = b.catalog.head_revision()
    with b.catalog.read() as rev:
        rels_before = dict(rev.relations)
    blobs_dir = (b.path / "blobs").resolve()
    real_fsync = os.fsync
    lock = threading.Lock()
    fail_count = 0

    def failing_fsync(fd: int) -> None:
        nonlocal fail_count
        p = _blob_file_for_fd(fd, blobs_dir)
        if p is not None:
            with lock:
                fail_count += 1
                should_fail = fail_count == 3
            if should_fail:
                raise OSError("simulated fsync EIO")
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", failing_fsync)

    with pytest.raises(OSError, match="simulated fsync EIO"):
        b.add_files("batch", more)

    assert b.catalog.head_revision() == rev_before
    with b.catalog.read() as rev:
        assert dict(rev.relations) == rels_before
    assert b.sql("SELECT count(*) FROM batch").fetchone()[0] == 1
    assert [p for p in objects(blobs_dir) if p.name.startswith(".stage-")] == []


@pytest.mark.parametrize("reopen", [False, True])
def test_retry_after_blob_file_sync_eio_syncs_blobs_and_dir_before_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reopen: bool
) -> None:
    bucket_path = tmp_path / f"bucket_file_eio_{reopen}"
    files = [tmp_path / "one.txt", tmp_path / "two.txt"]
    for f in files:
        f.write_text(f"payload-{f.name}\n", encoding="utf-8")

    b = laceleaf.open(bucket_path, create=True)
    try:
        blobs_dir = (b.path / "blobs").resolve()
        real_fsync = os.fsync

        def fail_blob_sync(fd: int) -> None:
            p = _blob_file_for_fd(fd, blobs_dir)
            if p is not None:
                raise OSError("sync failed")
            real_fsync(fd)

        with monkeypatch.context() as mp:
            mp.setattr(os, "fsync", fail_blob_sync)
            with pytest.raises(OSError, match="sync failed"):
                b.add_files("docs", files)

        # fsyncs staged blob before os.replace(), so a file-sync EIO leaves no blob or stage file behind.
        assert list(objects(blobs_dir)) == []
        assert b.sql("SELECT count(*) FROM docs").fetchone()[0] == 0

        if reopen:
            b.close()
            b = laceleaf.open(bucket_path)

        events = _spy_commit_sync_order(b, monkeypatch)
        summary = b.add_files("docs", files).summary
        assert summary.added == 2
        assert b.sql("SELECT count(*) FROM docs").fetchone()[0] == 2
        _assert_blob_sync_before_commit(events, expected_blobs=2)
    finally:
        b.close()


def test_retry_after_blobs_dir_fsync_eio_and_reopen_syncs_before_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bucket_path = tmp_path / "bucket_dir_eio"
    seed = tmp_path / "seed.txt"
    seed.write_text("seed-body\n", encoding="utf-8")
    incoming = [tmp_path / "alpha.txt", tmp_path / "beta.txt"]
    for f in incoming:
        f.write_text(f"incoming-{f.name}\n", encoding="utf-8")

    with laceleaf.open(bucket_path, create=True) as b:
        assert b.add_files("docs", [seed]).summary.added == 1
        blobs_dir = (b.path / "blobs").resolve()
        real_fsync_dir = blobs._fsync_dir

        def fail_blobs_dir_sync(directory: Path) -> None:
            if directory.resolve() == blobs_dir:
                raise OSError("dir fsync EIO")
            real_fsync_dir(directory)

        with monkeypatch.context() as mp:
            mp.setattr(blobs, "_fsync_dir", fail_blobs_dir_sync)
            with pytest.raises(OSError, match="dir fsync EIO"):
                b.add_files("docs", incoming)

        # Both incoming blobs were renamed into shards before dir fsync failed, while catalog holds only seed.
        assert len(list(objects(blobs_dir))) == 3
        assert b.sql("SELECT count(*) FROM docs").fetchone()[0] == 1

    # Reopen and retry: both uncommitted blobs + blobs/ dir must be synced before commit.
    with laceleaf.open(bucket_path) as reopened:
        events = _spy_commit_sync_order(reopened, monkeypatch)
        summary = reopened.add_files("docs", incoming).summary
        assert summary.added == 2
        assert reopened.sql("SELECT count(*) FROM docs").fetchone()[0] == 3
        _assert_blob_sync_before_commit(events, expected_blobs=2)


def test_preexisting_orphan_blob_is_synced_while_committed_duplicate_skips_resync(
    b: laceleaf.Bucket, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = b"orphan-or-duplicate-body\n"
    sha = hashlib.sha256(payload).hexdigest()
    blobs_dir = b.path / "blobs"
    blobs_dir.mkdir(parents=True, exist_ok=True)
    orphan_path = blobs_dir / f"{sha}.txt"
    orphan_path.write_bytes(payload)

    first = tmp_path / "first.txt"
    second = tmp_path / "second.txt"
    third = tmp_path / "third.txt"
    for p in (first, second, third):
        p.write_bytes(payload)

    # 1. Pre-existing uncommitted orphan in blobs/ must still be file-synced and dir-synced before commit.
    events_first = _spy_commit_sync_order(b, monkeypatch)
    assert b.add_files("docs", [first]).summary.added == 1
    _assert_blob_sync_before_commit(events_first, expected_blobs=1)

    # 2. Adding a duplicate in the same collection references an already-committed blob -> 0 blob/dir resyncs.
    events_second = _spy_commit_sync_order(b, monkeypatch)
    assert b.add_files("docs", [second]).summary.added == 1
    _assert_blob_sync_before_commit(events_second, expected_blobs=0)

    # 3. Adding a duplicate in another collection syncs in O(1) without scanning other collections.
    reads = spy_reads(monkeypatch, b)
    events_third = _spy_commit_sync_order(b, monkeypatch)
    assert b.add_files("other_docs", [third]).summary.added == 1
    assert not reads.queries("_files__docs")
    assert not reads.queries('"docs"')
    _assert_blob_sync_before_commit(events_third, expected_blobs=1)
