"""files lane: raw `files` relation, private probe layer, and the public projection."""
from __future__ import annotations

import hashlib
import importlib
import os
import sys
from pathlib import Path
from typing import Any

import av
import pytest
from conftest import make_pdf
from test_add_files_reprobe import _make_mp4

from laceleaf.core.engine import Core, export_static_manifest
from laceleaf.schema import FILES
from laceleaf.storage.shards import objects
from laceleaf.storage.sqlite import SQLiteCatalog

# the public `files` columns in order (`laceleaf.schema.FILES`).
FILES_COLUMNS = [
    "unit_ref", "file", "page_count", "duration", "sha256", "bytes", "blob", "added_at", "error",
    "kind", "mime", "width", "height", "has_audio", "has_video", "scope", "code",
]


def _vf() -> Any:
    """Import inside each test so a missing module fails the test rather than erroring its setup."""
    return importlib.import_module("laceleaf.sources.files")


@pytest.fixture
def env(tmp_path: Path) -> tuple[SQLiteCatalog, Core, Path]:
    root = tmp_path / "bucket"
    cat = SQLiteCatalog(root)
    drop = tmp_path / "drop"
    drop.mkdir()
    return cat, Core(cat, root), drop


def _revision(cat: Any) -> int:
    with cat.read() as rev:
        return rev.revision


def _files(core: Core, name: str = "files") -> dict[str, dict[str, Any]]:
    return {r["file"]: r for r in core.query_rows(f"SELECT * FROM {name} ORDER BY file")}


def _probes(core: Core, vf: Any, name: str = "files") -> list[dict[str, Any]]:
    return core.query_rows(f"SELECT * FROM {vf.probe_relation(name)} ORDER BY input_unit_ref")


def _sample(drop: Path) -> list[Path]:
    pdf = make_pdf(drop / "report.pdf", 2)
    mp4 = _make_mp4(drop / "clip.mp4")
    txt = drop / "notes.txt"
    txt.write_text("plain notes\n")
    return [pdf, mp4, txt]


# ---------------------------------------------------------------------------
# 1. Adding files
# ---------------------------------------------------------------------------

def test_add_files_stores_blobs_and_a_raw_relation_without_probe_columns(env) -> None:
    vf = _vf()
    cat, core, drop = env
    paths = _sample(drop)
    summary = vf.add_files(core, "files", paths, root=drop)
    assert (summary.added, summary.changed, summary.unchanged) == (3, 0, 0)

    with cat.read() as rev:
        raw = rev.relations[vf.files_relation("files")]
    assert raw.policy == "files"
    # Path, bytes identity and scope, plus arrival time and physical source for incremental imports.
    assert [c for c, _ in raw.schema] == ["file", "sha256", "blob", "scope", "added_at", "source_path"]

    rows = _files(core)
    assert set(rows) == {"report.pdf", "clip.mp4", "notes.txt"}
    for path in paths:
        row = rows[path.name]
        data = path.read_bytes()
        assert row["sha256"] == hashlib.sha256(data).hexdigest()
        assert Path(row["blob"]).parts == (row["sha256"][0], row["sha256"][1], Path(row["blob"]).name)
        assert Path(row["blob"]).name.startswith(row["sha256"])
        assert (core.root / "blobs" / row["blob"]).read_bytes() == data
        assert row["unit_ref"].startswith(f"{vf.files_relation('files')}:")


def test_unchanged_bytes_are_a_no_op_and_changed_bytes_get_a_new_version(env) -> None:
    vf = _vf()
    cat, core, drop = env
    paths = _sample(drop)
    vf.add_files(core, "files", paths, root=drop)
    before = _files(core)
    rev = _revision(cat)

    again = vf.add_files(core, "files", paths, root=drop)
    assert (again.added, again.changed, again.unchanged) == (0, 0, 3)
    assert again.notices == []
    assert _revision(cat) == rev
    assert _files(core) == before

    (drop / "notes.txt").write_text("edited notes, longer\n")
    edited = vf.add_files(core, "files", [drop / "notes.txt"], root=drop)
    assert (edited.added, edited.changed, edited.unchanged) == (0, 1, 0)
    after = _files(core)
    old_ref, new_ref = before["notes.txt"]["unit_ref"], after["notes.txt"]["unit_ref"]
    assert new_ref != old_ref
    assert new_ref.rsplit(".", 1)[0] == old_ref.rsplit(".", 1)[0]
    assert after["notes.txt"]["added_at"] == before["notes.txt"]["added_at"]
    assert after["notes.txt"]["bytes"] == len(b"edited notes, longer\n")
    for name in ("report.pdf", "clip.mp4"):
        assert after[name] == before[name]


def test_a_mapping_names_logical_paths(env) -> None:
    vf = _vf()
    _, core, drop = env
    txt = drop / "notes.txt"
    txt.write_text("hello")
    vf.add_files(core, "files", {"inbox/2026/notes.txt": txt})
    assert list(_files(core)) == ["inbox/2026/notes.txt"]


# ---------------------------------------------------------------------------
# 2. Probe layer
# ---------------------------------------------------------------------------

def test_probe_rows_are_keyed_by_bytes_version_and_decoder(env, monkeypatch) -> None:
    vf = _vf()
    cat, core, drop = env
    pdf = make_pdf(drop / "report.pdf", 2)
    vf.add_files(core, "files", {"a/report.pdf": pdf, "b/report-copy.pdf": pdf})

    with cat.read() as rev:
        probe = rev.relations[vf.probe_relation("files")]
    assert probe.policy == "derived"
    probes = _probes(core, vf)
    assert len(probes) == 1
    row = probes[0]
    assert row["input_unit_ref"] == f"{hashlib.sha256(pdf.read_bytes()).hexdigest()}:.pdf"
    assert row["probe_version"] == vf.PROBE_VERSION
    assert row["decoder_capability"] == vf.decoder_capability()
    assert (row["kind"], row["mime"], row["page_count"]) == ("pdf", "application/pdf", 2)

    present = vf.decoder_capability()
    assert av.__version__ in present
    with monkeypatch.context() as m:
        m.setitem(sys.modules, "av", None)
        absent = vf.decoder_capability()
    assert absent != present
    assert av.__version__ not in absent


# ---------------------------------------------------------------------------
# 3. Public projection and published edition
# ---------------------------------------------------------------------------

def test_files_projection_has_declared_columns_in_order_and_the_edition_carries_them(env) -> None:
    vf = _vf()
    cat, core, drop = env
    assert [f.name for f in FILES] == FILES_COLUMNS
    vf.add_files(core, "files", _sample(drop), root=drop)

    rows = core.query_rows("SELECT * FROM files ORDER BY file")
    assert [list(r) for r in rows] == [FILES_COLUMNS] * 3
    by_file = {r["file"]: r for r in rows}
    assert (by_file["report.pdf"]["kind"], by_file["report.pdf"]["page_count"]) == ("pdf", 2)
    clip = by_file["clip.mp4"]
    assert (clip["kind"], clip["mime"], clip["has_video"], clip["has_audio"]) == ("video", "video/mp4", True, False)
    assert clip["duration"] > 0 and clip["error"] is None
    notes = by_file["notes.txt"]
    assert notes["kind"] == "text" and notes["duration"] is None and notes["page_count"] is None
    assert all(r["scope"] is None for r in rows)

    with cat.read() as rev:
        manifest = export_static_manifest(rev)
    published = manifest["relations"]["files"]
    assert [c for c, _ in published["schema"]] == FILES_COLUMNS


# ---------------------------------------------------------------------------
# 4. Replacing reprobe=: decoder capability makes stale probes refreshable
# ---------------------------------------------------------------------------

def test_a_file_added_without_pyav_is_refreshed_once_pyav_is_available(env, monkeypatch) -> None:
    vf = _vf()
    cat, core, drop = env
    mp4 = _make_mp4(drop / "meeting.mp4")
    with monkeypatch.context() as m:
        m.setitem(sys.modules, "av", None)
        first = vf.add_files(core, "meetings", [mp4], root=drop)
        absent = vf.decoder_capability()
    before = _files(core, "meetings")["meeting.mp4"]
    assert before["duration"] is None
    error = before["error"]
    assert "PyAV" in error and "pip install" in error and "refresh" in error
    assert "reprobe" not in error
    assert any("meeting.mp4" in n and "refresh" in n and "reprobe" not in n for n in first.notices)
    assert _probes(core, vf, "meetings")[0]["decoder_capability"] == absent

    refreshed = vf.refresh_probes(core, "meetings")
    assert refreshed.refreshed == 1
    after = _files(core, "meetings")["meeting.mp4"]
    assert after["unit_ref"] == before["unit_ref"]
    assert after["duration"] is not None and after["duration"] > 0
    assert after["error"] is None
    assert (after["kind"], after["mime"]) == ("video", "video/mp4")
    assert (after["sha256"], after["blob"]) == (before["sha256"], before["blob"])
    assert _probes(core, vf, "meetings")[0]["decoder_capability"] == vf.decoder_capability()
    # Citations are not in yet; the duration and unit_ref above are what a time-range cite needs.

    rev = _revision(cat)
    again = vf.refresh_probes(core, "meetings")
    assert again.refreshed == 0
    assert _revision(cat) == rev


# ---------------------------------------------------------------------------
# 5. Recompute never erases neighbouring probe rows
# ---------------------------------------------------------------------------

def test_refresh_recomputes_only_stale_probes_and_keeps_neighbours(env, monkeypatch) -> None:
    vf = _vf()
    _, core, drop = env
    pdf = make_pdf(drop / "report.pdf", 1)
    vf.add_files(core, "files", [pdf], root=drop)
    txt = drop / "notes.txt"
    txt.write_text("no media fields here\n")
    with monkeypatch.context() as m:
        m.setitem(sys.modules, "av", None)
        vf.add_files(core, "files", [txt], root=drop)

    before = {p["input_unit_ref"]: p for p in _probes(core, vf)}
    assert len(before) == 2
    refreshed = vf.refresh_probes(core, "files")
    assert refreshed.refreshed == 1
    after = {p["input_unit_ref"]: p for p in _probes(core, vf)}
    pdf_key = f"{hashlib.sha256(pdf.read_bytes()).hexdigest()}:.pdf"
    txt_key = f"{hashlib.sha256(txt.read_bytes()).hexdigest()}:.txt"
    assert after[pdf_key] == before[pdf_key]
    assert after[txt_key]["unit_ref"] != before[txt_key]["unit_ref"]
    assert after[txt_key]["decoder_capability"] == vf.decoder_capability()
    text_row = _files(core)["notes.txt"]
    assert text_row["kind"] == "text"
    assert all(text_row[c] is None for c in ("page_count", "duration", "width", "height", "error"))


# ---------------------------------------------------------------------------
# 6. Duplicate-bytes notice
# ---------------------------------------------------------------------------

def _same_bytes(summary: Any) -> list[str]:
    return [n for n in summary.notices if "same bytes" in n]


def test_same_bytes_under_another_path_gives_a_non_blocking_notice(env) -> None:
    vf = _vf()
    _, core, drop = env
    mp4 = _make_mp4(drop / "meeting.mp4")
    vf.add_files(core, "meetings", [mp4], root=drop)
    summary = vf.add_files(core, "meetings", {"copies/meeting-copy.mp4": mp4})
    assert summary.added == 1
    assert _same_bytes(summary) == ["copies/meeting-copy.mp4: same bytes as meeting.mp4 in 'meetings'; both are kept"]
    assert set(_files(core, "meetings")) == {"meeting.mp4", "copies/meeting-copy.mp4"}
    assert len(_probes(core, vf, "meetings")) == 1


def test_overwrite_in_the_same_call_is_not_a_duplicate(env) -> None:
    vf = _vf()
    _, core, drop = env
    (drop / "a.txt").write_text("bytes X")
    vf.add_files(core, "files", [drop / "a.txt"], root=drop)

    (drop / "a.txt").write_text("bytes Y, longer")
    (drop / "new_x.txt").write_text("bytes X")
    summary = vf.add_files(core, "files", [drop / "a.txt", drop / "new_x.txt"], root=drop)
    assert (summary.added, summary.changed) == (1, 1)
    assert _same_bytes(summary) == []


def test_swapping_bytes_between_two_files_is_not_a_duplicate(env) -> None:
    vf = _vf()
    _, core, drop = env
    (drop / "a.txt").write_text("bytes X")
    (drop / "b.txt").write_text("bytes Y, longer")
    vf.add_files(core, "files", [drop / "a.txt", drop / "b.txt"], root=drop)

    (drop / "a.txt").write_text("bytes Y, longer")
    (drop / "b.txt").write_text("bytes X")
    summary = vf.add_files(core, "files", [drop / "a.txt", drop / "b.txt"], root=drop)
    assert summary.changed == 2
    assert _same_bytes(summary) == []


def test_two_new_paths_with_the_same_bytes_in_one_call(env) -> None:
    vf = _vf()
    _, core, drop = env
    (drop / "a.txt").write_text("bytes X")
    summary = vf.add_files(core, "files", {"a.txt": drop / "a.txt", "z.txt": drop / "a.txt"})
    assert summary.added == 2
    assert _same_bytes(summary) == ["z.txt: same bytes as a.txt in 'files'; both are kept"]


# ---------------------------------------------------------------------------
# 7. Name collisions are refused before any blob or relation is written
# ---------------------------------------------------------------------------

def _blob_files(core: Core) -> list[Path]:
    blobs = core.root / "blobs"
    return sorted(objects(blobs)) if blobs.exists() else []


def _refused_without_writes(cat: Any, core: Core, vf: Any, drop: Path, collection: str) -> None:
    txt = drop / "notes.txt"
    txt.write_text("hello")
    with cat.read() as rev:
        before = (rev.revision, set(rev.relations))
    with pytest.raises(vf.LaceleafError) as err:
        vf.add_files(core, collection, [txt], root=drop)
    assert err.value.code == "name_collision"
    with cat.read() as rev:
        assert (rev.revision, set(rev.relations)) == before
    assert _blob_files(core) == []


def test_an_unrelated_view_named_like_the_collection_is_refused(env) -> None:
    vf = _vf()
    cat, core, drop = env
    core.save_view("docs", "SELECT 1 AS x")
    _refused_without_writes(cat, core, vf, drop, "docs")
    assert core.query_rows("SELECT * FROM docs") == [{"x": 1}]


def test_a_case_insensitive_clash_with_the_collection_commits_nothing(env) -> None:
    vf = _vf()
    cat, core, drop = env
    core.write_keyed("Docs", [{"id": 1}], keys=["id"])
    _refused_without_writes(cat, core, vf, drop, "docs")


@pytest.mark.parametrize(
    "companion",
    ["_files__docs", "_file_meta__docs", "_FILE_META__Docs", "_probe_in__docs", "_probe__docs", "_PROBE__Docs"],
)
def test_an_existing_companion_name_is_refused(env, companion) -> None:
    vf = _vf()
    cat, core, drop = env
    core.write_keyed(companion, [{"id": 1}], keys=["id"])
    _refused_without_writes(cat, core, vf, drop, "docs")


def test_an_existing_collection_with_a_replaced_companion_is_refused(env) -> None:
    vf = _vf()
    cat, core, drop = env
    (drop / "a.txt").write_text("first")
    vf.add_files(core, "docs", [drop / "a.txt"], root=drop)
    core.drop("docs")
    core.write_keyed("docs", [{"id": 1}], keys=["id"])
    blobs = _blob_files(core)
    with cat.read() as rev:
        before = rev.revision
    (drop / "b.txt").write_text("second")
    with pytest.raises(vf.LaceleafError) as err:
        vf.add_files(core, "docs", [drop / "b.txt"], root=drop)
    assert err.value.code == "name_collision"
    assert _revision(cat) == before
    assert _blob_files(core) == blobs
    with pytest.raises(vf.LaceleafError) as err:
        vf.refresh_probes(core, "docs")
    assert err.value.code == "name_collision"


# ---------------------------------------------------------------------------
# 8. Input validation
# ---------------------------------------------------------------------------

def test_an_unreadable_file_is_an_invalid_argument(env) -> None:
    vf = _vf()
    _, core, drop = env
    locked = drop / "locked.txt"
    locked.write_text("secret")
    locked.chmod(0)
    try:
        if os.access(locked, os.R_OK):
            pytest.skip("running with permissions that ignore chmod 000")
        with pytest.raises(vf.LaceleafError) as err:
            vf.add_files(core, "files", [locked], root=drop)
        assert err.value.code == "invalid_argument"
        assert "locked.txt" in str(err.value)
    finally:
        locked.chmod(0o644)


def test_a_root_below_the_file_is_not_inside_root(env) -> None:
    vf = _vf()
    _, core, drop = env
    (drop / "sub").mkdir()
    with pytest.raises(vf.LaceleafError) as err:
        vf.add_files(core, "files", [drop], root=drop / "sub")
    assert err.value.code == "invalid_argument"
    assert "not inside root" in str(err.value)


def test_a_mapping_with_root_is_an_invalid_argument(env) -> None:
    vf = _vf()
    _, core, drop = env
    (drop / "a.txt").write_text("x")
    with pytest.raises(vf.LaceleafError) as err:
        vf.add_files(core, "files", {"a.txt": drop / "a.txt"}, root=drop)
    assert err.value.code == "invalid_argument"


def test_a_collection_created_by_another_writer_mid_add_is_refused(env, monkeypatch) -> None:
    """Writer A reads the names, writer B creates `docs`, then A must refuse without orphans or live blobs."""
    from laceleaf.media import blobs

    vf = _vf()
    cat, core, drop = env
    other = Core(SQLiteCatalog(core.root), core.root)
    real_copy = blobs.copy_and_hash
    fired: list[bool] = []

    def copy_then_let_b_in(src: Any, dst: Any) -> str:
        if not fired:
            fired.append(True)
            other.write_keyed("docs", [{"id": 7}], keys=["id"])
        return real_copy(src, dst)

    monkeypatch.setattr(blobs, "copy_and_hash", copy_then_let_b_in)
    (drop / "a.txt").write_text("from A")
    with pytest.raises(vf.LaceleafError) as err:
        vf.add_files(core, "docs", [drop / "a.txt"], root=drop)
    assert fired and err.value.code == "name_collision"
    with cat.read() as rev:
        assert set(rev.relations) == {"docs"}
        assert rev.relations["docs"].policy == "keyed"
    assert core.query_rows("SELECT id FROM docs") == [{"id": 7}]
    assert _blob_files(core) == []


# ---------------------------------------------------------------------------
# 9. A probe refresh during a run makes the affected unit stale, not wrong
# ---------------------------------------------------------------------------

def test_a_probe_refresh_mid_run_stales_only_the_refreshed_file(env, monkeypatch) -> None:
    import laceleaf
    from laceleaf.pipeline.calls import run

    vf = _vf()
    _, core, drop = env
    mp4 = _make_mp4(drop / "meeting.mp4")
    pdf = make_pdf(drop / "report.pdf", 1)
    monkeypatch.setitem(sys.modules, "av", None)
    vf.add_files(core, "files", [mp4, pdf], root=drop)
    assert _files(core)["meeting.mp4"]["duration"] is None

    @laceleaf.tool(columns={"file": str, "duration": float}, version=1)
    def read_duration(row):
        if row["file"] == "meeting.mp4" and sys.modules.get("av") is None:
            sys.modules["av"] = av
            # Both probes were made without PyAV; the PDF recomputes to identical values.
            assert vf.refresh_probes(core, "files").refreshed == 2
        return {"file": row["file"], "duration": row["duration"]}

    first = run(core, read_duration, over="files", into="durations")
    assert (first.processed, first.dropped) == (2, 1)
    assert core.query_rows("SELECT file, duration FROM durations") == [{"file": "report.pdf", "duration": None}]

    # run_core runs every unit it is handed; which units the saved runner reuses is covered by
    # test_a_probe_refresh_mid_run_saved_runner_reruns_only_the_refreshed_file.
    retry = run(core, read_duration, over="files", into="durations")
    assert (retry.processed, retry.dropped) == (2, 0)
    rows = {r["file"]: r["duration"] for r in core.query_rows("SELECT file, duration FROM durations")}
    assert rows["report.pdf"] is None
    assert rows["meeting.mp4"] is not None and rows["meeting.mp4"] > 0


def test_a_probe_refresh_mid_run_saved_runner_reruns_only_the_refreshed_file(tmp_path, monkeypatch) -> None:
    import laceleaf

    drop = tmp_path / "drop"
    drop.mkdir()
    mp4 = _make_mp4(drop / "meeting.mp4")
    pdf = make_pdf(drop / "report.pdf", 1)
    monkeypatch.setitem(sys.modules, "av", None)
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_files("files", [mp4, pdf], root=drop)
        assert _files(b.core)["meeting.mp4"]["duration"] is None
        calls: list[str] = []

        @laceleaf.tool(columns={"duration": float}, version=1)
        def read_duration(f):
            calls.append(f.file)
            if f.file == "report.pdf" and sys.modules.get("av") is None:
                sys.modules["av"] = av
                # Both probes were made without PyAV; the PDF recomputes to identical values.
                assert _vf().refresh_probes(b.core, "files").refreshed == 2
            return {"duration": f.duration}

        # The saved runner never calls a tool on a video probed without PyAV: the mp4 unit fails
        # before its call, then the refresh during the PDF call fixes its probe.
        first = b.run(read_duration, over="files", into="durations").summary
        assert (first.processed, first.failed, calls) == (2, 1, ["report.pdf"])
        assert first.failures[0][1].startswith("corrupt_file: meeting.mp4: could not be read as video without PyAV")
        assert b.sql("SELECT file, duration FROM durations").fetchall() == [("report.pdf", None)]

        calls.clear()
        retry = b.run(read_duration, over="files", into="durations").summary
        assert (retry.reused, retry.processed, retry.failed) == (1, 1, 0)
        assert calls == ["meeting.mp4"]
        rows = dict(b.sql("SELECT file, duration FROM durations").fetchall())
        assert rows["report.pdf"] is None
        assert rows["meeting.mp4"] is not None and rows["meeting.mp4"] > 0


# ---------------------------------------------------------------------------
# 10. Stat cache, made-doc file_path, and extension-aware probe/blob dedup
# ---------------------------------------------------------------------------

def _install_all_hash_spies(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, Path]]:
    """Record every full-file hash pass across sha256_file, copy_and_hash, and stage_if_changed."""
    from laceleaf.media import blobs

    calls: list[tuple[str, Path]] = []
    real_sha = blobs.sha256_file
    real_copy = blobs.copy_and_hash
    real_stage = blobs.stage_if_changed

    def spy_sha(path: str | Path) -> str:
        calls.append(("sha256_file", Path(path)))
        return real_sha(path)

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

    monkeypatch.setattr(blobs, "sha256_file", spy_sha)
    monkeypatch.setattr(blobs, "copy_and_hash", spy_copy)
    monkeypatch.setattr(blobs, "stage_if_changed", spy_stage)
    return calls


def _stage_files(core: Core) -> list[Path]:
    blobs_dir = core.root / "blobs"
    return sorted(p for p in objects(blobs_dir) if p.name.startswith(".stage-")) if blobs_dir.exists() else []


def test_sync_folder_stat_cache_hits_updates_and_prunes(env, monkeypatch, tmp_path: Path) -> None:
    import shutil

    vf = _vf()
    cat, core, drop = env
    outside = tmp_path / "outside"
    outside.mkdir()

    a = drop / "a.txt"
    b = drop / "b.txt"
    a.write_bytes(b"aaaa")
    b.write_bytes(b"bbbb")
    target_1 = outside / "t1.txt"
    target_2 = outside / "t2.txt"
    target_1.write_bytes(b"1111")
    target_2.write_bytes(b"2222")
    st_t1 = os.stat(target_1)
    os.utime(target_2, ns=(st_t1.st_atime_ns, st_t1.st_mtime_ns))
    link = drop / "link.txt"
    link.symlink_to(target_1)

    def _file_meta_stat_keys() -> set[str]:
        with cat.read() as rev:
            fdesc = rev.relations[vf.files_relation("files")]
            assert "stat_cache" not in fdesc.meta
            assert not any(k.startswith("source:") for k in fdesc.meta)
            meta_rel = vf.file_meta_relation("files")
            if meta_rel not in rev.relations:
                return set()
        rows = core.query_rows(
            f'SELECT path, stat_size, stat_mtime_ns, stat_ino FROM "{vf.file_meta_relation("files")}"'
        )
        return {
            str(r["path"])
            for r in rows
            if r["stat_size"] is not None and r["stat_mtime_ns"] is not None and r["stat_ino"] is not None
        }

    vf.sync_folder(core, "files", drop)
    with cat.read() as rev:
        desc0 = rev.relations[vf.files_relation("files")]
    assert "stat_cache" not in desc0.meta
    assert _file_meta_stat_keys() == {"a.txt", "b.txt", "link.txt"}

    calls = _install_all_hash_spies(monkeypatch)

    # Unchanged re-sync hits stat_cache with 0 hash calls and 0 revision bump.
    rev0 = _revision(cat)
    s0 = vf.sync_folder(core, "files", drop)
    assert (s0.added, s0.changed, s0.unchanged, s0.removed) == (0, 0, 3, 0)
    assert calls == []
    assert _revision(cat) == rev0

    # Touching a.txt hashes once and updates descriptor meta without rewriting Parquet parts.
    st_a0 = os.stat(a)
    os.utime(a, ns=(st_a0.st_atime_ns, st_a0.st_mtime_ns + 5_000_000_000))
    parts_before = desc0.parts
    s_touch = vf.sync_folder(core, "files", drop)
    assert (s_touch.added, s_touch.changed, s_touch.unchanged, s_touch.removed) == (0, 0, 3, 0)
    assert len(calls) == 1
    with cat.read() as rev:
        desc_touch = rev.relations[vf.files_relation("files")]
    assert desc_touch.parts == parts_before

    # Next re-sync after touch makes 0 hash calls and 0 revision bump.
    calls.clear()
    rev_touch = _revision(cat)
    assert vf.sync_folder(core, "files", drop).unchanged == 3
    assert calls == [] and _revision(cat) == rev_touch

    # Restoring pre-touch mtime with modified bytes misses the persisted touched stat_cache.
    with a.open("r+b") as fh:
        fh.write(b"zzzz")
    os.utime(a, ns=(st_a0.st_atime_ns, st_a0.st_mtime_ns))
    s_revert = vf.sync_folder(core, "files", drop)
    assert (s_revert.changed, s_revert.unchanged) == (1, 2)
    assert len(calls) == 1

    # Atomic replace and symlink retarget with same size + mtime_ns change st_ino -> detected.
    calls.clear()
    st_b = os.stat(b)
    repl = tmp_path / "b_repl.txt"
    repl.write_bytes(b"cccc")
    os.utime(repl, ns=(st_b.st_atime_ns, st_b.st_mtime_ns))
    os.replace(repl, b)
    link.unlink()
    link.symlink_to(target_2)
    s_ino = vf.sync_folder(core, "files", drop)
    assert (s_ino.changed, s_ino.unchanged) == (2, 1)
    assert len(calls) == 2

    # Move updates stat_cache keys; remove and drop_files prune deleted keys.
    calls.clear()
    (drop / "sub").mkdir()
    shutil.move(str(a), str(drop / "sub" / "a.txt"))
    vf.sync_folder(core, "files", drop)
    assert _file_meta_stat_keys() == {"sub/a.txt", "b.txt", "link.txt"}
    calls.clear()
    assert vf.sync_folder(core, "files", drop).unchanged == 3
    assert calls == []

    (drop / "sub" / "a.txt").unlink()
    vf.sync_folder(core, "files", drop)
    assert _file_meta_stat_keys() == {"b.txt", "link.txt"}

    vf.drop_files(core, "files", ["b.txt", "link.txt"])
    assert _file_meta_stat_keys() == set()


def test_bucket_file_path_resolves_imported_and_made_docs_and_refuses_invalid(tmp_path: Path) -> None:
    import laceleaf
    from laceleaf.errors import LaceleafError

    sub = tmp_path / "sub"
    sub.mkdir()
    pdf = make_pdf(sub / "case.pdf", ["Page one", "Page two"])

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_files("inbox", [pdf], root=tmp_path)
        file_ref = b.sql("SELECT unit_ref FROM inbox WHERE file = 'sub/case.pdf'").fetchone()[0]
        assert b.file_path(file_ref) == b.file_path("inbox", "sub/case.pdf") == b.file_path("inbox", "sub//case.pdf")

        @laceleaf.tool(columns={"doc": laceleaf.Document})
        def first_page(f: laceleaf.File) -> dict[str, Any]:
            return {"doc": f.pages(1, 1)}

        b["inbox"].run(first_page, into="splits")
        doc_ref, doc_file = b.sql('SELECT unit_ref, file FROM "splits.doc"').fetchone()
        assert b.file_path("splits.doc", doc_file) == b.file_path(doc_ref)
        assert b.file_path("splits.doc", doc_file).read_bytes().startswith(b"%PDF-")

        with pytest.raises(LaceleafError) as exc_unknown_col:
            b.file_path("no_such_collection", "a.pdf")
        assert exc_unknown_col.value.code == "unknown_name"

        with pytest.raises(LaceleafError) as exc_not_files:
            b.file_path("splits", "a.pdf")
        assert exc_not_files.value.code == "unknown_name"

        with pytest.raises(LaceleafError) as exc_unknown_file:
            b.file_path("splits.doc", "missing.pdf")
        assert exc_unknown_file.value.code == "unknown_ref"

        make_pdf(sub / "case.pdf", ["Replaced"])
        b.add_files("inbox", [pdf], root=tmp_path)
        with pytest.raises(LaceleafError) as exc_gone:
            b.file_path(file_ref)
        assert exc_gone.value.code == "gone"


def test_identical_bytes_with_different_extensions_get_distinct_probes_and_blobs(env, monkeypatch) -> None:
    import zipfile

    vf = _vf()
    _, core, drop = env

    def make_ooxml(path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(path, "w") as zf:   # fixed timestamps: identical bytes however long the writes take
            zf.writestr(zipfile.ZipInfo("[Content_Types].xml", date_time=(2020, 1, 1, 0, 0, 0)), "<Types/>")
            zf.writestr(zipfile.ZipInfo("xl/workbook.xml", date_time=(2020, 1, 1, 0, 0, 0)), "<wb/>")
        return path

    extless = make_ooxml(drop / "budget")
    zipped = make_ooxml(drop / "workbook.zip")
    xlsm = make_ooxml(drop / "macros.xlsm")
    xlsm_upper = make_ooxml(drop / "sub" / "macros_copy.XLSM")
    sha = hashlib.sha256(extless.read_bytes()).hexdigest()
    assert hashlib.sha256(xlsm.read_bytes()).hexdigest() == sha

    with monkeypatch.context() as m:
        m.setitem(sys.modules, "av", None)
        vf.add_files(core, "files", [extless, zipped, xlsm, xlsm_upper], root=drop)

    rows = _files(core)
    xlsx_mime = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    xlsm_mime = "application/vnd.ms-excel.sheet.macroEnabled.12"
    assert (rows["budget"]["mime"], rows["budget"]["blob"]) == (xlsx_mime, f"{sha[0]}/{sha[1]}/{sha}.xlsx")
    assert (rows["workbook.zip"]["mime"], rows["workbook.zip"]["blob"]) == (xlsx_mime, f"{sha[0]}/{sha[1]}/{sha}.xlsx")
    assert (rows["macros.xlsm"]["mime"], rows["macros.xlsm"]["blob"]) == (xlsm_mime, f"{sha[0]}/{sha[1]}/{sha}.xlsm")
    assert (rows["sub/macros_copy.XLSM"]["mime"], rows["sub/macros_copy.XLSM"]["blob"]) == (xlsm_mime, f"{sha[0]}/{sha[1]}/{sha}.xlsm")

    probe_keys = {p["input_unit_ref"] for p in _probes(core, vf)}
    assert probe_keys == {f"{sha}:", f"{sha}:.zip", f"{sha}:.xlsm"}

    # Refreshing stale probes updates all three extension-keyed rows cleanly.
    refreshed = vf.refresh_probes(core, "files")
    assert refreshed.refreshed == 3
    assert {p["input_unit_ref"] for p in _probes(core, vf)} == probe_keys


def test_sync_folder_rename_across_extension_resolves_destination_probe_and_blob(env, tmp_path: Path) -> None:
    import shutil
    import zipfile

    vf = _vf()
    _, core, drop = env

    def write_ooxml(path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(path, "w") as zf:   # fixed timestamps: identical bytes however long the writes take
            zf.writestr(zipfile.ZipInfo("[Content_Types].xml", date_time=(2020, 1, 1, 0, 0, 0)), "<Types/>")
            zf.writestr(zipfile.ZipInfo("xl/workbook.xml", date_time=(2020, 1, 1, 0, 0, 0)), "<wb/>")
        return path

    book = write_ooxml(drop / "book")
    sha = hashlib.sha256(book.read_bytes()).hexdigest()
    vf.sync_folder(core, "files", drop)
    before = _files(core)["book"]
    orig_ref = before["unit_ref"]
    assert before["blob"] == f"{sha[0]}/{sha[1]}/{sha}.xlsx"

    # Rename extensionless workbook to book.xlsm and sync
    xlsm = drop / "book.xlsm"
    book.rename(xlsm)
    vf.sync_folder(core, "files", drop)

    # Copy to copy.xlsm and sync again
    copy_xlsm = drop / "copy.xlsm"
    shutil.copyfile(xlsm, copy_xlsm)
    vf.sync_folder(core, "files", drop)

    # Compare against a fresh import of the exact same book.xlsm bytes
    fresh_dir = tmp_path / "fresh_src"
    fresh_dir.mkdir(parents=True, exist_ok=True)
    fresh_xlsm = fresh_dir / "book.xlsm"
    shutil.copyfile(xlsm, fresh_xlsm)
    vf.add_files(core, "fresh", [fresh_xlsm], root=fresh_dir)
    fresh_row = _files(core, "fresh")["book.xlsm"]

    rows = _files(core)
    assert rows["book.xlsm"]["unit_ref"] == orig_ref
    for name in ("book.xlsm", "copy.xlsm"):
        assert (rows[name]["kind"], rows[name]["mime"], rows[name]["blob"]) == (
            fresh_row["kind"],
            fresh_row["mime"],
            fresh_row["blob"],
        )
        assert (core.root / "blobs" / rows[name]["blob"]).is_file()


def test_single_pass_hashing_for_add_sync_and_cross_extension_rename(env, monkeypatch) -> None:
    import zipfile

    vf = _vf()
    _, core, drop = env
    calls = _install_all_hash_spies(monkeypatch)

    prefix_1_5m = b"P" * 1_500_000
    small_same = drop / "small_same.txt"
    small_diff = drop / "small_diff.txt"
    big_unchanged = drop / "big_unchanged.bin"
    big_late = drop / "big_late.bin"
    small_same.write_bytes(b"aaaa")
    small_diff.write_bytes(b"short")
    big_unchanged.write_bytes(b"U" * 1_500_000)
    big_late.write_bytes(prefix_1_5m + b"T" * 200_000)
    all_paths = [small_same, small_diff, big_unchanged, big_late]

    # 1. Initial add_files: 1 hash pass per new file, no leftover .stage-* files.
    s_add = vf.add_files(core, "docs", all_paths, root=drop)
    assert (s_add.added, s_add.changed, s_add.unchanged) == (4, 0, 0)
    assert len(calls) == 4
    assert _stage_files(core) == []

    # 2. Re-adding unchanged files via add_files: 1 hash pass each, no .stage-* files.
    calls.clear()
    s_same = vf.add_files(core, "docs", all_paths, root=drop)
    assert (s_same.added, s_same.changed, s_same.unchanged) == (0, 0, 4)
    assert len(calls) == 4
    assert _stage_files(core) == []

    # 3. Updating same-size, different-size, and >1 MiB files via add_files: 1 hash pass per file.
    calls.clear()
    small_same.write_bytes(b"bbbb")
    small_diff.write_bytes(b"much-longer-replacement")
    big_late.write_bytes(prefix_1_5m + b"X" * 200_000)
    s_edit = vf.add_files(core, "docs", all_paths, root=drop)
    assert (s_edit.added, s_edit.changed, s_edit.unchanged) == (0, 3, 1)
    assert len(calls) == 4
    assert _stage_files(core) == []
    rows = _files(core, "docs")
    for p in all_paths:
        expected = p.read_bytes()
        assert rows[p.name]["sha256"] == hashlib.sha256(expected).hexdigest()
        assert (core.root / "blobs" / rows[p.name]["blob"]).read_bytes() == expected

    # 4. sync_folder: initial sync (1 pass/file), unchanged (0), touch (1), changed (1), cross-ext rename (1).
    sync_dir = drop / "sync_dir"
    sync_dir.mkdir()
    note = sync_dir / "note.txt"
    note.write_bytes(b"alpha")
    book = sync_dir / "book"
    with zipfile.ZipFile(book, "w") as zf:
        zf.writestr("[Content_Types].xml", "<Types/>")
        zf.writestr("xl/workbook.xml", "<wb/>")

    calls.clear()
    s0 = vf.sync_folder(core, "synced", sync_dir)
    assert (s0.added, s0.changed, s0.unchanged, s0.removed) == (2, 0, 0, 0)
    assert len(calls) == 2
    assert _stage_files(core) == []

    calls.clear()
    s1 = vf.sync_folder(core, "synced", sync_dir)
    assert (s1.added, s1.changed, s1.unchanged, s1.removed) == (0, 0, 2, 0)
    assert calls == []

    # Touch note.txt without changing content: 1 hash pass, no staged files.
    calls.clear()
    st_note = os.stat(note)
    os.utime(note, ns=(st_note.st_atime_ns, st_note.st_mtime_ns + 5_000_000_000))
    s_touch = vf.sync_folder(core, "synced", sync_dir)
    assert (s_touch.added, s_touch.changed, s_touch.unchanged, s_touch.removed) == (0, 0, 2, 0)
    assert len(calls) == 1
    assert _stage_files(core) == []

    # Modify note.txt (same size + different size): 1 hash pass each.
    calls.clear()
    note.write_bytes(b"omega")
    s_mod_same = vf.sync_folder(core, "synced", sync_dir)
    assert (s_mod_same.changed, s_mod_same.unchanged) == (1, 1)
    assert len(calls) == 1
    assert _stage_files(core) == []

    calls.clear()
    note.write_bytes(b"omega-extended")
    s_mod_diff = vf.sync_folder(core, "synced", sync_dir)
    assert (s_mod_diff.changed, s_mod_diff.unchanged) == (1, 1)
    assert len(calls) == 1
    assert _stage_files(core) == []

    # Cross-extension rename needing a new blob: book -> book.xlsm hashes book.xlsm ONCE.
    calls.clear()
    book_xlsm = sync_dir / "book.xlsm"
    book.rename(book_xlsm)
    s_rename = vf.sync_folder(core, "synced", sync_dir)
    assert (s_rename.added, s_rename.changed, s_rename.unchanged, s_rename.removed) == (0, 0, 2, 0)
    assert len(calls) == 1
    assert _stage_files(core) == []
    synced_rows = _files(core, "synced")
    assert synced_rows["book.xlsm"]["blob"].endswith(".xlsm")
    assert (core.root / "blobs" / synced_rows["book.xlsm"]["blob"]).read_bytes() == book_xlsm.read_bytes()


def test_mid_ingest_file_change_and_read_error_clean_up_staged_files(env, monkeypatch) -> None:
    from laceleaf.media import blobs

    vf = _vf()
    _, core, drop = env
    doc = drop / "doc.txt"
    doc.write_bytes(b"initial")
    other = drop / "other.txt"
    other.write_bytes(b"other-content")

    # 1. File changes during copy_and_hash -> LaceleafError("conflict"), no leftover .stage-* files.
    real_copy = blobs.copy_and_hash

    def mutate_during_copy(src: Any, dst: Any) -> str:
        sha = real_copy(src, dst)
        if Path(src) == doc:
            doc.write_bytes(b"mutated-mid-ingest")
        return sha

    with monkeypatch.context() as mp:
        mp.setattr(blobs, "copy_and_hash", mutate_during_copy)
        with pytest.raises(vf.LaceleafError) as err:
            vf.add_files(core, "docs", [other, doc], root=drop)
    assert err.value.code == "conflict"
    assert "changed while it was being added" in str(err.value)
    assert _blob_files(core) == []

    # 2. Read failure after another file was already staged -> LaceleafError("invalid_argument"), no leftover .stage-*.
    def fail_on_doc(src: Any, dst: Any) -> str:
        if Path(src) == doc:
            raise OSError("simulated read error")
        return real_copy(src, dst)

    with monkeypatch.context() as mp:
        mp.setattr(blobs, "copy_and_hash", fail_on_doc)
        with pytest.raises(vf.LaceleafError) as err2:
            vf.add_files(core, "docs", [other, doc], root=drop)
    assert err2.value.code == "invalid_argument"
    assert "doc.txt" in str(err2.value)
    assert _blob_files(core) == []

    # 3. Same-size existing file mutating during stage_if_changed -> LaceleafError("conflict"), no leftover .stage-*.
    doc.write_bytes(b"aaaa")
    vf.add_files(core, "docs", [doc], root=drop)
    blobs_before = _blob_files(core)
    doc.write_bytes(b"bbbb")
    real_stage = blobs.stage_if_changed

    def mutate_during_stage(src: Any, stage_factory: Any, old_sha: str, *, old_blob: Path | None = None) -> Any:
        res = real_stage(src, stage_factory, old_sha, old_blob=old_blob)
        doc.write_bytes(b"cccc-longer")
        return res

    with monkeypatch.context() as mp:
        mp.setattr(blobs, "stage_if_changed", mutate_during_stage)
        with pytest.raises(vf.LaceleafError) as err3:
            vf.add_files(core, "docs", [doc], root=drop)
    assert err3.value.code == "conflict"
    assert "changed while it was being added" in str(err3.value)
    assert _stage_files(core) == []
    assert _blob_files(core) == blobs_before


# ---------------------------------------------------------------------------
# 11. Single synced folder per collection (no mixing with manual add_files)
# ---------------------------------------------------------------------------

def test_one_synced_folder_per_collection_and_no_manual_mix(env, tmp_path: Path) -> None:
    vf = _vf()
    cat, core, _ = env
    folder_a = tmp_path / "folder_a"
    folder_b = tmp_path / "folder_b"
    manual_dir = tmp_path / "manual_dir"
    for d in (folder_a, folder_b, manual_dir):
        d.mkdir()
    (folder_a / "a1.txt").write_text("a1")
    (folder_b / "b1.txt").write_text("b1")
    manual_file = manual_dir / "m.txt"
    manual_file.write_text("manual")

    # 1. Initial sync records single sync_root and syncs cleanly.
    s1 = vf.sync_folder(core, "docs", folder_a)
    assert (s1.added, s1.changed, s1.unchanged, s1.removed) == (1, 0, 0, 0)
    with cat.read() as rev:
        assert rev.relations[vf.files_relation("docs")].meta["sync_root"] == str(folder_a.resolve())

    # 2. Re-syncing the SAME folder adds, updates, and drops cleanly.
    (folder_a / "a1.txt").write_text("a1 edited")
    (folder_a / "a2.txt").write_text("a2")
    s2 = vf.sync_folder(core, "docs", folder_a)
    assert (s2.added, s2.changed, s2.unchanged, s2.removed) == (1, 1, 0, 0)
    (folder_a / "a2.txt").unlink()
    s3 = vf.sync_folder(core, "docs", folder_a)
    assert (s3.added, s3.changed, s3.unchanged, s3.removed) == (0, 0, 1, 1)

    # 3. Syncing a DIFFERENT folder under a DIFFERENT prefix raises invalid_argument without mutating.
    rev_before = _revision(cat)
    with pytest.raises(vf.LaceleafError, match="prefix") as err_diff:
        vf.sync_folder(core, "docs", folder_b, prefix="b")
    assert err_diff.value.code == "invalid_argument"
    assert _revision(cat) == rev_before

    # 4. Syncing the SAME folder with a DIFFERENT prefix raises invalid_argument without mutating.
    with pytest.raises(vf.LaceleafError, match="prefix") as err_prefix:
        vf.sync_folder(core, "docs", folder_a, prefix="sub")
    assert err_prefix.value.code == "invalid_argument"
    assert _revision(cat) == rev_before

    # 5. Manual add_files onto a synced collection raises invalid_argument without mutating.
    with pytest.raises(vf.LaceleafError, match="synced collection") as err_manual:
        vf.add_files(core, "docs", [manual_file])
    assert err_manual.value.code == "invalid_argument"
    assert _revision(cat) == rev_before

    # 3b. Syncing a DIFFERENT folder under the same prefix re-points the mirror to it.
    s_b = vf.sync_folder(core, "docs", folder_b)
    assert (s_b.added, s_b.changed, s_b.unchanged, s_b.removed) == (1, 0, 0, 1)
    with cat.read() as rev:
        assert rev.relations[vf.files_relation("docs")].meta["sync_root"] == str(folder_b.resolve())
    with pytest.raises(vf.LaceleafError, match="synced collection"):
        vf.add_files(core, "docs", [manual_file])

    # 6. Syncing onto a collection that already has manual files raises invalid_argument without mutating.
    vf.add_files(core, "manual_docs", [manual_file])
    rev_manual = _revision(cat)
    with pytest.raises(vf.LaceleafError, match="manually added") as err_sync_manual:
        vf.sync_folder(core, "manual_docs", folder_a)
    assert err_sync_manual.value.code == "invalid_argument"
    assert _revision(cat) == rev_manual

    # Even after dropping manual files, the manual collection still refuses sync_folder.
    vf.drop_files(core, "manual_docs", "m.txt")
    with pytest.raises(vf.LaceleafError, match="manually added") as err_sync_empty_manual:
        vf.sync_folder(core, "manual_docs", folder_a)
    assert err_sync_empty_manual.value.code == "invalid_argument"

    # 7. Syncing a second folder into its own separate collection works cleanly.
    s_b = vf.sync_folder(core, "docs_b", folder_b)
    assert s_b.added == 1
    assert set(_files(core, "docs")) == {"b1.txt"}  # re-pointed in 3b
    assert set(_files(core, "docs_b")) == {"b1.txt"}


def test_file_meta_table_keeps_files_descriptor_meta_constant_and_hidden(tmp_path: Path) -> None:
    import json

    import pyarrow.parquet as pq

    import laceleaf
    from laceleaf.relation import _scrub_duckdb_error
    from laceleaf.sources import files as vf

    copied_dir, linked_dir, synced_dir = tmp_path / "copied_src", tmp_path / "linked_src", tmp_path / "synced_src"
    for d in (copied_dir, linked_dir, synced_dir):
        d.mkdir()
    copied_files, linked_files = [], []
    for i in range(12):
        cp = copied_dir / f"c{i:02d}.txt"
        cp.write_text(f"copied-{i}\n", encoding="utf-8")
        copied_files.append(cp)
        lp = linked_dir / f"l{i:02d}.txt"
        lp.write_text(f"linked-{i}\n", encoding="utf-8")
        linked_files.append(lp)
        (synced_dir / f"s{i:02d}.txt").write_text(f"synced-{i}\n", encoding="utf-8")

    bdir, remote_dir = tmp_path / "bucket", tmp_path / "remote"
    with laceleaf.open(bdir, create=True) as b:
        b.add_files("copied", copied_files, root=copied_dir, copy=True)
        b.add_files("linked", linked_files, root=linked_dir, copy=False)
        b.sync_folder("synced", synced_dir, copy=False)

        with b.core.catalog.read() as rev:
            for col in ("copied", "linked", "synced"):
                fdesc = rev.relations[vf.files_relation(col)]
                assert "stat_cache" not in fdesc.meta and not any(k.startswith("source:") for k in fdesc.meta)
                assert len(json.dumps(fdesc.meta)) < 512
            meta_rel = vf.file_meta_relation("synced")
            mdesc = rev.relations[meta_rel]
            assert (mdesc.policy, mdesc.keys, mdesc.meta) == ("keyed", ("path",), {"internal": True, "file_meta_for": "synced"})
            assert mdesc.schema == (
                ("path", "VARCHAR"), ("manual_source", "VARCHAR"),
                ("stat_size", "BIGINT"), ("stat_mtime_ns", "VARCHAR"), ("stat_ino", "VARCHAR"),
            )
            assert meta_rel not in export_static_manifest(rev)["relations"]

        assert vf.file_meta_relation("synced") not in b.names()
        assert "_file_meta__" not in _scrub_duckdb_error("Binder Error in _file_meta__synced")

        # Touch one synced file: delta write to _file_meta__synced only; _files__synced parts & unit_refs untouched.
        refs_before = dict(b.sql("SELECT file, unit_ref FROM synced").fetchall())
        with b.core.catalog.read() as rev:
            files_parts_before = rev.relations[vf.files_relation("synced")].parts
            meta_parts_before = rev.relations[vf.file_meta_relation("synced")].parts
        s0 = synced_dir / "s00.txt"
        st0 = os.stat(s0)
        os.utime(s0, ns=(st0.st_atime_ns, st0.st_mtime_ns + 5_000_000_000))
        assert b.sync_folder("synced", synced_dir, copy=False).summary.unchanged == 12
        assert dict(b.sql("SELECT file, unit_ref FROM synced").fetchall()) == refs_before
        with b.core.catalog.read() as rev:
            assert rev.relations[vf.files_relation("synced")].parts == files_parts_before
            assert len(rev.relations[vf.file_meta_relation("synced")].parts) == len(meta_parts_before) + 1
            new_delta_part = rev.relations[vf.file_meta_relation("synced")].parts[-1]
        assert pq.read_metadata(b.core.data_dir / new_delta_part).num_rows == 1

        rev_before = b.catalog.head_revision()
        b.sync_folder("synced", synced_dir, copy=False)
        assert b.catalog.head_revision() == rev_before

        b.publish(remote_dir.as_uri())
        latest = json.loads((remote_dir / "latest").read_text(encoding="utf-8"))
        pub_manifest = json.loads((remote_dir / "manifests" / f"{latest['manifest']}.json").read_text(encoding="utf-8"))
        assert not any(name.startswith("_file_meta__") for name in pub_manifest["relations"])
        assert not any(name.startswith("_file_meta__") for name in pub_manifest["read"]["relations"])
        with b.core.catalog.read() as rev:
            assert all(part not in pub_manifest["files"] for part in rev.relations[vf.file_meta_relation("synced")].parts)


def test_file_meta_snapshot_restore_drop_and_gc(tmp_path: Path) -> None:
    import laceleaf
    from laceleaf.sources import files as vf

    synced_dir = tmp_path / "synced_src"
    synced_dir.mkdir()
    for i in range(6):
        (synced_dir / f"s{i:02d}.txt").write_text(f"synced-{i}\n", encoding="utf-8")

    with laceleaf.open(tmp_path / "bucket", create=True) as b:
        b.sync_folder("synced", synced_dir, copy=False)
        b.snapshot("snap1")
        b.drop_files("synced", ["s00.txt", "s01.txt"])
        remaining_meta = {
            r["path"] for r in b.core.query_rows(f'SELECT path FROM "{vf.file_meta_relation("synced")}"')
        }
        assert remaining_meta == {f"s{i:02d}.txt" for i in range(2, 6)}

        b.restore("snap1")
        restored_meta = {
            r["path"] for r in b.core.query_rows(f'SELECT path FROM "{vf.file_meta_relation("synced")}"')
        }
        assert restored_meta == {f"s{i:02d}.txt" for i in range(6)}

        with b.core.catalog.read() as rev:
            meta_parts_to_reclaim = list(rev.relations[vf.file_meta_relation("synced")].parts)
        b.drop("synced")
        with b.core.catalog.read() as rev:
            assert vf.file_meta_relation("synced") not in rev.relations
            assert vf.files_relation("synced") not in rev.relations
        b.drop_snapshot("snap1")
        b.gc()
        for part in meta_parts_to_reclaim:
            assert not (b.core.data_dir / part).exists()


def test_file_meta_manual_source_without_source_path_column(env, tmp_path: Path) -> None:
    vf = _vf()
    cat, core, drop = env
    other = tmp_path / "other"
    other.mkdir()
    a1 = drop / "a.txt"
    a2 = other / "a.txt"
    twin = other / "a_twin.txt"
    a1.write_text("hello", encoding="utf-8")
    a2.write_text("different", encoding="utf-8")
    twin.write_text("hello", encoding="utf-8")

    # Reserve without `source_path` column to exercise `_file_meta__<col>.manual_source`.
    vf._reserve(core, "legacy_manual", manual=False)
    vf.add_files(core, "legacy_manual", [a1], copy=False)

    with cat.read() as rev:
        fdesc = rev.relations[vf.files_relation("legacy_manual")]
        assert "source_path" not in dict(fdesc.schema)
        assert not any(k.startswith("source:") for k in fdesc.meta)
        assert "stat_cache" not in fdesc.meta
        assert vf.file_meta_relation("legacy_manual") in rev.relations

    meta_rows = core.query_rows(
        f'SELECT path, manual_source FROM "{vf.file_meta_relation("legacy_manual")}" ORDER BY path'
    )
    assert meta_rows == [{"path": "a.txt", "manual_source": str(a1.resolve())}]

    # Implicit collision from a different source path is refused.
    with pytest.raises(vf.LaceleafError, match="already exists from"):
        vf.add_files(core, "legacy_manual", [a2], copy=False)

    # Re-adding the same physical file reuses its logical path without churning revisions.
    rev_same = _revision(cat)
    s_same = vf.add_files(core, "legacy_manual", [a1], copy=False)
    assert (s_same.added, s_same.changed, s_same.unchanged) == (0, 0, 1)
    assert _revision(cat) == rev_same

    # Updating manual_source with identical bytes updates _file_meta__ without bumping _files__ unit_ref.
    ref_before = _files(core, "legacy_manual")["a.txt"]["unit_ref"]
    s_twin = vf.add_files(core, "legacy_manual", {"a.txt": twin}, copy=True)
    assert (s_twin.added, s_twin.changed, s_twin.unchanged) == (0, 0, 1)
    assert _files(core, "legacy_manual")["a.txt"]["unit_ref"] == ref_before
    meta_rows_after = core.query_rows(
        f'SELECT path, manual_source FROM "{vf.file_meta_relation("legacy_manual")}" ORDER BY path'
    )
    assert meta_rows_after == [{"path": "a.txt", "manual_source": str(twin.resolve())}]

    # drop_files prunes manual_source from _file_meta__.
    vf.drop_files(core, "legacy_manual", ["a.txt"])
    assert core.query_rows(f'SELECT path FROM "{vf.file_meta_relation("legacy_manual")}"') == []

    # Direct Core.drop on _files__<col> also drops _file_meta__<col>.
    core.drop("legacy_manual")
    core.drop(vf.probe_relation("legacy_manual"))
    core.drop(vf._probe_input("legacy_manual"))
    core.drop(vf.files_relation("legacy_manual"))
    with cat.read() as rev:
        assert vf.file_meta_relation("legacy_manual") not in rev.relations
        assert vf.files_relation("legacy_manual") not in rev.relations


def test_file_meta_handles_uint64_inode_above_int64_max(env, monkeypatch, tmp_path: Path) -> None:
    vf = _vf()
    cat, core, drop = env
    target = drop / "hi_ino.txt"
    target.write_bytes(b"high-inode-payload")
    target_resolved = target.resolve()
    high_ino = (1 << 63) + 100

    class _StatProxy:
        def __init__(self, inner: os.stat_result, ino: int) -> None:
            self._inner = inner
            self.st_ino = ino

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

    real_stat = os.stat

    def _patched_stat(path: Any, *args: Any, **kwargs: Any) -> Any:
        res = real_stat(path, *args, **kwargs)
        if not args and not kwargs and isinstance(path, (str, Path, os.PathLike)):
            try:
                if Path(path).resolve() == target_resolved:
                    return _StatProxy(res, high_ino)
            except OSError:
                pass
        return res

    monkeypatch.setattr(os, "stat", _patched_stat)
    s1 = vf.sync_folder(core, "files", drop, copy=False)
    assert (s1.added, s1.changed, s1.unchanged, s1.removed) == (1, 0, 0, 0)

    state = vf._state(core, "files")
    assert state is not None
    assert state.stat_cache["hi_ino.txt"][2] == high_ino

    calls = _install_all_hash_spies(monkeypatch)
    rev_before = _revision(cat)
    s2 = vf.sync_folder(core, "files", drop, copy=False)
    assert (s2.added, s2.changed, s2.unchanged, s2.removed) == (0, 0, 1, 0)
    assert calls == []
    assert _revision(cat) == rev_before


def test_file_meta_handles_mtime_ns_above_int64_max(env, monkeypatch) -> None:
    vf = _vf()
    cat, core, drop = env
    target = drop / "far_future.txt"
    target.write_bytes(b"far-future-mtime")
    high_mtime_ns = 10_000_000_000_000_000_000
    clamped = False
    try:
        os.utime(target, ns=(0, high_mtime_ns))
        clamped = os.stat(target).st_mtime_ns != high_mtime_ns
    except (OSError, OverflowError):
        clamped = True

    if clamped:
        real_stat = os.stat
        target_resolved = target.resolve()

        class _MtimeStatProxy:
            def __init__(self, inner: os.stat_result) -> None:
                self._inner = inner
                self.st_mtime_ns = high_mtime_ns

            def __getattr__(self, name: str) -> Any:
                return getattr(self._inner, name)

        def _patched_stat(path: Any, *args: Any, **kwargs: Any) -> Any:
            res = real_stat(path, *args, **kwargs)
            if not args and not kwargs and isinstance(path, (str, Path, os.PathLike)):
                try:
                    if Path(path).resolve() == target_resolved:
                        return _MtimeStatProxy(res)
                except OSError:
                    pass
            return res

        monkeypatch.setattr(os, "stat", _patched_stat)

    s1 = vf.sync_folder(core, "files", drop, copy=False)
    assert (s1.added, s1.changed, s1.unchanged, s1.removed) == (1, 0, 0, 0)

    state = vf._state(core, "files")
    assert state is not None
    assert state.stat_cache["far_future.txt"][1] == high_mtime_ns

    calls = _install_all_hash_spies(monkeypatch)
    rev_before = _revision(cat)
    s2 = vf.sync_folder(core, "files", drop, copy=False)
    assert (s2.added, s2.changed, s2.unchanged, s2.removed) == (0, 0, 1, 0)
    assert calls == []
    assert _revision(cat) == rev_before
