"""Tests for free-space-aware LRU cache eviction, ETag-safe atime tracking, and snapshot cache normalization."""
from __future__ import annotations

import concurrent.futures
import json
import math
import os
import shutil
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from conftest import make_pdf
from PIL import Image

import laceleaf
from laceleaf.storage import disk_cache as cache_mod
from laceleaf.storage.shards import object_path, objects
from laceleaf.ui import dispatch, page_url, peaks_url
from laceleaf.ui import routes as routes_mod


def _hdrs(resp: Any) -> dict[str, str]:
    return {k.lower(): v for k, v in resp.headers}


def _make_wav(path: Path, *, seconds: float = 2.0, freq: float = 440.0, rate: int = 8000) -> Path:
    t = np.arange(int(rate * seconds), dtype=np.float64) / rate
    samples = 0.7 * np.sin(2.0 * math.pi * freq * t)
    pcm = np.round(np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(pcm.tobytes())
    return path


def _make_exif_rotated_jpeg(path: Path) -> Path:
    img = Image.new("RGB", (40, 20), color=(20, 120, 200))
    exif = Image.Exif()
    exif[274] = 6  # 90 deg CW
    img.save(path, format="JPEG", exif=exif.tobytes())
    return path


def _set_times(path: Path, *, atime_s: float, mtime_s: float) -> None:
    os.utime(path, ns=(int(atime_s * 1e9), int(mtime_s * 1e9)))


def _usage(total: int, free: int) -> Any:
    return shutil._ntuple_diskusage(total=total, used=total - free, free=free)


def _clear_cache_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "LACELEAF_CACHE_MAX_BYTES",
        "LACELEAF_CACHE_MIN_FREE_BYTES",
        "LACELEAF_CACHE_MIN_FREE_FRACTION",
        "LACELEAF_CACHE_MIN_AGE_SECONDS",
    ):
        monkeypatch.delenv(var, raising=False)


def _mock_deficit(monkeypatch: pytest.MonkeyPatch, need: int) -> None:
    min_free = need * 2
    target_free = int(math.ceil(min_free * cache_mod._FREE_HYSTERESIS_MULTIPLIER))
    monkeypatch.setenv("LACELEAF_CACHE_MIN_FREE_BYTES", str(min_free))
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: _usage(total=min_free * 20, free=target_free - need))


def test_zero_directory_walk_when_free_space_above_threshold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_cache_env(monkeypatch)
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: _usage(total=100_000_000, free=50_000_000))

    def fail_walk(_directory: Path) -> Any:
        raise AssertionError("maybe_evict should not walk cache dirs when free space is healthy")

    monkeypatch.setattr(cache_mod, "objects", fail_walk)

    pdf = make_pdf(tmp_path / "doc.pdf", ["hello"])
    wav = _make_wav(tmp_path / "clip.wav")
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_files("files", [pdf, wav], root=tmp_path)
        rows = {r["file"]: r["unit_ref"] for r in b["files"].rows()}
        assert b.render_page(rows["doc.pdf"], dpi=50, page=1).is_file()
        assert b.render_peaks(rows["clip.wav"])["bins"] == 20


def test_free_space_eviction_orders_oldest_across_pages_and_peaks_protects_core_files_and_regenerates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_cache_env(monkeypatch)
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: _usage(total=10_000_000, free=5_000_000))

    pdf = make_pdf(tmp_path / "doc.pdf", ["page one", "page two", "page three"])
    wav1 = _make_wav(tmp_path / "clip1.wav", seconds=2.0, freq=440.0)
    wav2 = _make_wav(tmp_path / "clip2.wav", seconds=2.0, freq=660.0)

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_files("files", [pdf, wav1, wav2], root=tmp_path)
        rows = {r["file"]: r for r in b["files"].rows()}

        page1 = b.render_page(rows["doc.pdf"]["unit_ref"], dpi=50, page=1)
        page2 = b.render_page(rows["doc.pdf"]["unit_ref"], dpi=50, page=2)
        b.render_peaks(rows["clip1.wav"]["unit_ref"])
        b.render_peaks(rows["clip2.wav"]["unit_ref"])
        peak1 = object_path(b.core.root / "cache" / "peaks", f"{rows['clip1.wav']['sha256']}_peaks.bin")
        peak2 = object_path(b.core.root / "cache" / "peaks", f"{rows['clip2.wav']['sha256']}_peaks.bin")

        # Dotfiles in both cache dirs and core storage files must never be evicted.
        stage_page = page1.parent / ".stage-in-progress.png"
        stage_peak = peak1.parent / ".stage-in-progress.bin"
        stage_page.write_bytes(b"staging-page" * 100)
        stage_peak.write_bytes(b"staging-peak" * 100)
        blobs_before = sorted(p for p in objects(b.core.root / "blobs"))
        parquets_before = sorted((b.core.root / "data").rglob("*.parquet"))
        catalog_db = b.core.root / "catalog.sqlite3"
        assert blobs_before and parquets_before and catalog_db.is_file()

        # Interleaved LRU order across pages + peaks: page1 (oldest), peak1, page2, peak2 (newest).
        now = time.time()
        for f, age in ((page1, 400), (peak1, 300), (page2, 200), (peak2, 100), (stage_page, 900), (stage_peak, 900)):
            _set_times(f, atime_s=now - age, mtime_s=now - age)

        # Deficit slightly larger than page1 evicts oldest two (page1 + peak1) and preserves page2, peak2, and exclude.
        _mock_deficit(monkeypatch, page1.stat().st_size + max(1, peak1.stat().st_size // 2))
        page3 = b.render_page(rows["doc.pdf"]["unit_ref"], dpi=50, page=3)

        assert not page1.exists() and not peak1.exists()
        assert page2.is_file() and peak2.is_file() and page3.is_file()
        assert stage_page.is_file() and stage_peak.is_file()
        assert sorted(p for p in objects(b.core.root / "blobs")) == blobs_before
        assert sorted((b.core.root / "data").rglob("*.parquet")) == parquets_before
        assert catalog_db.is_file()

        # Restore healthy free space and verify evicted page + peaks regenerate cleanly.
        monkeypatch.setattr(shutil, "disk_usage", lambda _p: _usage(total=10_000_000, free=5_000_000))
        assert b.render_page(rows["doc.pdf"]["unit_ref"], dpi=50, page=1) == page1 and page1.is_file()
        assert b.render_peaks(rows["clip1.wav"]["unit_ref"])["bins"] == 20 and peak1.is_file()


def test_atime_touch_preserves_etag_304_and_refreshes_lru_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_cache_env(monkeypatch)
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: _usage(total=10_000_000, free=5_000_000))

    pdf = make_pdf(tmp_path / "doc.pdf", ["p1", "p2"])
    wav1 = _make_wav(tmp_path / "a1.wav", freq=440.0)
    wav2 = _make_wav(tmp_path / "a2.wav", freq=660.0)
    rot = _make_exif_rotated_jpeg(tmp_path / "rot.jpg")

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_files("files", [pdf, wav1, wav2, rot], root=tmp_path)
        rows = {r["file"]: r for r in b["files"].rows()}

        p1 = b.render_page(rows["doc.pdf"]["unit_ref"], dpi=50, page=1)
        p2 = b.render_page(rows["doc.pdf"]["unit_ref"], dpi=50, page=2)
        rot_png = b.render_surface(rows["rot.jpg"]["unit_ref"])
        b.render_peaks(rows["a1.wav"]["unit_ref"])
        b.render_peaks(rows["a2.wav"]["unit_ref"])
        a1_bin = object_path(b.core.root / "cache" / "peaks", f"{rows['a1.wav']['sha256']}_peaks.bin")
        a2_bin = object_path(b.core.root / "cache" / "peaks", f"{rows['a2.wav']['sha256']}_peaks.bin")

        now = time.time()
        for f in (p1, a1_bin, rot_png):
            _set_times(f, atime_s=now - 300, mtime_s=now - 300)
        for f in (p2, a2_bin):
            _set_times(f, atime_s=now - 120, mtime_s=now - 120)

        mtimes_before = (p1.stat().st_mtime_ns, a1_bin.stat().st_mtime_ns, rot_png.stat().st_mtime_ns)
        r_p1 = dispatch(b, "GET", page_url(rows["doc.pdf"]["unit_ref"], page=1, dpi=50))
        r_a1 = dispatch(b, "GET", peaks_url(rows["a1.wav"]["unit_ref"]))
        r_rot = dispatch(b, "GET", page_url(rows["rot.jpg"]["unit_ref"], dpi=50))
        assert r_p1 is not None and r_a1 is not None and r_rot is not None
        assert (r_p1.status, r_a1.status, r_rot.status) == (200, 200, 200)

        # mtime unchanged (ETag preserved) while atime jumped ahead of p2/a2.
        assert (p1.stat().st_mtime_ns, a1_bin.stat().st_mtime_ns, rot_png.stat().st_mtime_ns) == mtimes_before
        assert min(p1.stat().st_atime_ns, a1_bin.stat().st_atime_ns, rot_png.stat().st_atime_ns) > p2.stat().st_atime_ns

        # Conditional 304 matches and throttled atime does not rewrite within 60s.
        atimes_after_hit = (p1.stat().st_atime_ns, a1_bin.stat().st_atime_ns)
        r_p1_304 = dispatch(
            b, "GET", page_url(rows["doc.pdf"]["unit_ref"], page=1, dpi=50), headers={"If-None-Match": _hdrs(r_p1)["etag"]}
        )
        r_a1_304 = dispatch(
            b, "GET", peaks_url(rows["a1.wav"]["unit_ref"]), headers={"If-None-Match": _hdrs(r_a1)["etag"]}
        )
        assert r_p1_304 is not None and r_p1_304.status == 304
        assert r_a1_304 is not None and r_a1_304.status == 304
        assert (p1.stat().st_atime_ns, a1_bin.stat().st_atime_ns) == atimes_after_hit

        # Eviction removes now-oldest p2 and a2 while recently-hit p1, a1, rot_png survive.
        _mock_deficit(monkeypatch, p2.stat().st_size + max(1, a2_bin.stat().st_size // 2))
        assert cache_mod.maybe_evict(b.core.root) == 2
        assert not p2.exists() and not a2_bin.exists()
        assert p1.is_file() and a1_bin.is_file() and rot_png.is_file()


def test_env_max_bytes_override_hysteresis_and_non_blocking_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_root = tmp_path / "bucket"
    pages = cache_root / "cache" / "pages"
    peaks = cache_root / "cache" / "peaks"
    pages.mkdir(parents=True)
    peaks.mkdir(parents=True)

    f1 = pages / "aaaa_p1_d50.png"
    f2 = peaks / "bbbb_peaks.bin"
    f3 = pages / "cccc_p1_d50.png"
    for idx, f in enumerate((f1, f2, f3), start=1):
        f.write_bytes(b"x" * 1000)
        _set_times(f, atime_s=1_700_000_000 + idx * 100, mtime_s=1_700_000_000 + idx * 100)

    # Disk space is healthy, but explicit LACELEAF_CACHE_MAX_BYTES=2500 triggers cap eviction down to 80% (2000).
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: _usage(total=100_000_000, free=50_000_000))
    monkeypatch.setenv("LACELEAF_CACHE_MAX_BYTES", "2500")
    monkeypatch.delenv("LACELEAF_CACHE_MIN_FREE_BYTES", raising=False)
    monkeypatch.setenv("LACELEAF_CACHE_MIN_FREE_FRACTION", "not-a-float")  # invalid env ignored safely

    # Non-blocking lock: if another eviction is already active, maybe_evict returns 0 immediately.
    lock = cache_mod._evict_lock(cache_root)
    assert lock.acquire(blocking=False)
    try:
        assert cache_mod.maybe_evict(cache_root, exclude=f3) == 0
        assert f1.is_file() and f2.is_file() and f3.is_file()
    finally:
        lock.release()

    # Once unlocked, evicts oldest (f1) so remaining total (2000) <= low_water (2000), keeping f2 & exclude f3.
    assert cache_mod.maybe_evict(cache_root, exclude=f3) == 1
    assert not f1.exists() and f2.is_file() and f3.is_file()

    # Default 5% free-space fraction and explicit LACELEAF_CACHE_MIN_FREE_FRACTION trigger eviction cleanly.
    monkeypatch.delenv("LACELEAF_CACHE_MAX_BYTES", raising=False)
    monkeypatch.delenv("LACELEAF_CACHE_MIN_FREE_FRACTION", raising=False)
    # 5% of 100_000 = 5_000; free=4_900 < 5_000 -> target=6_000 -> need=1_100 -> evicts f2 (1000), keeps exclude f3.
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: _usage(total=100_000, free=4_900))
    assert cache_mod.maybe_evict(cache_root, exclude=f3) == 1
    assert not f2.exists() and f3.is_file()

    # Explicit LACELEAF_CACHE_MIN_FREE_FRACTION=0.20 triggers when free=15_000 < 20_000.
    f4 = peaks / "dddd_peaks.bin"
    f4.write_bytes(b"y" * 1000)
    old_ts = time.time() - 120.0
    _set_times(f4, atime_s=old_ts, mtime_s=old_ts)
    monkeypatch.setenv("LACELEAF_CACHE_MIN_FREE_FRACTION", "0.20")
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: _usage(total=100_000, free=15_000))
    assert cache_mod.maybe_evict(cache_root, exclude=f3) == 1
    assert not f4.exists() and f3.is_file()


def test_snapshot_cache_root_normalized_across_pages_oriented_images_and_peaks(tmp_path: Path) -> None:
    pdf = make_pdf(tmp_path / "doc.pdf", ["snap page"])
    rot = _make_exif_rotated_jpeg(tmp_path / "rot.jpg")
    wav = _make_wav(tmp_path / "audio.wav")
    bdir = tmp_path / "bucket"

    with laceleaf.open(bdir, create=True) as b:
        b.add_files("files", [pdf, rot, wav], root=tmp_path)
        rows = {r["file"]: r["unit_ref"] for r in b["files"].rows()}
        b.snapshot("v1")

    with laceleaf.open(bdir, snapshot="v1") as snap:
        assert snap._scratch_dir is not None
        scratch = snap._scratch_dir.resolve()

        p_page = snap.render_page(rows["doc.pdf"], dpi=50, page=1).resolve()
        p_surf = snap.render_surface(rows["doc.pdf"], dpi=50, page=1).resolve()
        p_rot = snap.render_surface(rows["rot.jpg"]).resolve()
        peaks_data = snap.render_peaks(rows["audio.wav"])
        assert peaks_data["bins"] == 20

        # Both render_page and render_surface(PDF) hit the exact same normalized <scratch>/cache/pages path.
        assert p_page == p_surf
        assert p_page.is_relative_to(scratch / "cache" / "pages")
        assert p_rot.is_relative_to(scratch / "cache" / "pages")
        assert not (scratch / "pages").exists()
        assert len(list(objects(scratch / "cache" / "peaks"))) == 1
        assert not (bdir / "cache").exists()


def test_linked_external_cache_evicts_old_files_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_cache_env(monkeypatch)
    old_ts = time.time() - 300.0
    monkeypatch.setenv("LACELEAF_CACHE_MIN_FREE_BYTES", "1000000")

    ext_cache = tmp_path / "external-ssd-cache"
    (ext_cache / "pages").mkdir(parents=True)
    (ext_cache / "peaks").mkdir(parents=True)
    ext_old_page = ext_cache / "pages" / "aaaa_p1_d150.png"
    ext_old_peak = ext_cache / "peaks" / "bbbb_peaks.bin"
    ext_fresh_page = ext_cache / "pages" / "cccc_p1_d150.png"
    for f in (ext_old_page, ext_old_peak, ext_fresh_page):
        f.write_bytes(b"cached-bytes" * 200)
    _set_times(ext_old_page, atime_s=old_ts - 60.0, mtime_s=old_ts - 60.0)
    _set_times(ext_old_peak, atime_s=old_ts, mtime_s=old_ts)

    bucket_ext = tmp_path / "bucket_ext"
    (bucket_ext / "blobs").mkdir(parents=True)
    blob_keep = bucket_ext / "blobs" / "0000_blob.pdf"
    blob_keep.write_bytes(b"blob-original" * 200)
    _set_times(blob_keep, atime_s=old_ts, mtime_s=old_ts)
    (bucket_ext / "cache").symlink_to(ext_cache, target_is_directory=True)

    usage_targets: list[Path] = []

    def _recording_usage(p: Path) -> Any:
        usage_targets.append(Path(p))
        return _usage(total=2_000_000, free=0)

    monkeypatch.setattr(shutil, "disk_usage", _recording_usage)
    assert cache_mod.maybe_evict(bucket_ext) == 2
    assert not ext_old_page.exists() and not ext_old_peak.exists()
    assert ext_fresh_page.is_file()
    assert blob_keep.is_file()
    assert usage_targets and usage_targets[-1].resolve() == ext_cache.resolve()


def test_symlinked_cache_subdirs_and_protected_targets_are_never_evicted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_cache_env(monkeypatch)
    old_ts = time.time() - 300.0
    monkeypatch.setenv("LACELEAF_CACHE_MIN_FREE_BYTES", "1000000")
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: _usage(total=2_000_000, free=0))

    # <bucket>/cache/pages -> <bucket>/blobs never evicts originals (even when files are old).
    root_blobs = tmp_path / "root_blobs"
    (root_blobs / "blobs").mkdir(parents=True)
    (root_blobs / "cache").mkdir(parents=True)
    orig_blob = root_blobs / "blobs" / "aaaa_p1_d150.png"
    orig_blob.write_bytes(b"real-blob-original" * 200)
    _set_times(orig_blob, atime_s=old_ts, mtime_s=old_ts)
    (root_blobs / "cache" / "pages").symlink_to(root_blobs / "blobs", target_is_directory=True)
    assert cache_mod.maybe_evict(root_blobs) == 0
    assert orig_blob.is_file()

    # <bucket>/cache/pages -> external originals dir never evicts originals.
    originals = tmp_path / "originals"
    originals.mkdir()
    orig_file = originals / "aaaa_p1_d150.png"
    orig_file.write_bytes(b"real-original" * 200)
    _set_times(orig_file, atime_s=old_ts, mtime_s=old_ts)

    root_ext_orig = tmp_path / "root_ext_orig"
    (root_ext_orig / "cache").mkdir(parents=True)
    (root_ext_orig / "cache" / "pages").symlink_to(originals, target_is_directory=True)
    assert cache_mod.maybe_evict(root_ext_orig) == 0
    assert orig_file.is_file()

    # <bucket>/cache -> <bucket>/blobs or <bucket>/parts is rejected cleanly.
    for protected_name in ("blobs", "parts"):
        root_prot = tmp_path / f"root_prot_{protected_name}"
        (root_prot / protected_name / "pages").mkdir(parents=True)
        prot_file = root_prot / protected_name / "pages" / "dddd_p1_d150.png"
        prot_file.write_bytes(b"protected-data" * 200)
        _set_times(prot_file, atime_s=old_ts, mtime_s=old_ts)
        (root_prot / "cache").symlink_to(root_prot / protected_name, target_is_directory=True)
        assert cache_mod.maybe_evict(root_prot) == 0
        assert prot_file.is_file()

    # Symlinked file or symlinked shard dir inside cache/pages never touches originals.
    root_inner = tmp_path / "root_inner"
    (root_inner / "cache" / "pages").mkdir(parents=True)
    (root_inner / "cache" / "pages" / "evil_link.png").symlink_to(orig_file)
    (root_inner / "cache" / "pages" / "a").symlink_to(originals, target_is_directory=True)
    assert cache_mod.maybe_evict(root_inner) == 0
    assert orig_file.is_file()


def test_recent_use_grace_window_protects_fresh_files_and_counts_toward_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_cache_env(monkeypatch)
    assert cache_mod.DEFAULT_MIN_EVICT_AGE_SECONDS == 60.0

    cache_root = tmp_path / "bucket"
    pages = cache_root / "cache" / "pages"
    pages.mkdir(parents=True)

    old_file = pages / "aaaa_p1_d72.png"
    fresh_file = pages / "bbbb_p1_d72.png"
    old_file.write_bytes(b"o" * 1000)
    fresh_file.write_bytes(b"f" * 1000)
    old_ts = time.time() - 120.0
    _set_times(old_file, atime_s=old_ts, mtime_s=old_ts)

    # Under MAX_BYTES=1500, fresh_file (1000B) still counts toward total_cache_bytes (2000B > 1500B),
    # triggering eviction of old_file while fresh_file is protected by the 60s grace window.
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: _usage(total=10_000_000, free=9_000_000))
    monkeypatch.setenv("LACELEAF_CACHE_MAX_BYTES", "1500")
    monkeypatch.setenv("LACELEAF_CACHE_MIN_AGE_SECONDS", "invalid")  # falls back safely to 60s
    assert cache_mod.maybe_evict(cache_root) == 1
    assert not old_file.exists() and fresh_file.is_file()

    # Even under full-disk pressure (free=0), fresh_file within 60s is NOT evicted.
    monkeypatch.delenv("LACELEAF_CACHE_MAX_BYTES", raising=False)
    monkeypatch.setenv("LACELEAF_CACHE_MIN_FREE_BYTES", "1000000")
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: _usage(total=2_000_000, free=0))
    assert cache_mod.maybe_evict(cache_root) == 0
    assert fresh_file.is_file()

    # Setting LACELEAF_CACHE_MIN_AGE_SECONDS=0 disables the grace window and evicts immediately.
    monkeypatch.setenv("LACELEAF_CACHE_MIN_AGE_SECONDS", "0")
    assert cache_mod.maybe_evict(cache_root) == 1
    assert not fresh_file.exists()


def test_concurrent_full_disk_render_stress_preserves_all_fresh_pages_and_blobs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_cache_env(monkeypatch)
    # Full-disk pressure on real disk_usage while keeping default 60s grace window active.
    monkeypatch.setenv("LACELEAF_CACHE_MIN_FREE_BYTES", str(10**15))

    pdf = make_pdf(tmp_path / "stress.pdf", [f"Stress page {i}" for i in range(1, 41)])
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_files("files", [pdf], root=tmp_path)
        pdf_ref = b["files"].rows()[0]["unit_ref"]
        blobs_before = sorted(p for p in objects(b.core.root / "blobs"))
        assert blobs_before

        # Seed one stale cache file (> 60s old) to confirm eviction actually runs during the stress test.
        stale = b.core.root / "cache" / "pages" / "0000_stale_p1_d50.png"
        stale.parent.mkdir(parents=True, exist_ok=True)
        stale.write_bytes(b"stale" * 200)
        old_ts = time.time() - 300.0
        _set_times(stale, atime_s=old_ts, mtime_s=old_ts)

        def _render_and_read(page_num: int) -> bytes:
            rendered = b.render_page(pdf_ref, dpi=50, page=page_num)
            time.sleep(0.002)
            return rendered.read_bytes()

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(_render_and_read, range(1, 41)))

        assert len(results) == 40
        assert all(data.startswith(b"\x89PNG\r\n\x1a\n") for data in results)
        assert not stale.exists()
        assert sorted(p for p in objects(b.core.root / "blobs")) == blobs_before


def test_page_route_retries_once_on_file_not_found(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_cache_env(monkeypatch)
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: _usage(total=100_000_000, free=50_000_000))

    pdf = make_pdf(tmp_path / "doc.pdf", ["Retry page 1"])
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_files("files", [pdf], root=tmp_path)
        pdf_ref = b["files"].rows()[0]["unit_ref"]

        # 1. First _serve_file unlinks cached PNG & raises FileNotFoundError -> retry succeeds with 200.
        real_serve = routes_mod._serve_file
        page_serve_calls = 0

        def _flaky_serve_raise(path: Path, **kwargs: Any) -> Any:
            nonlocal page_serve_calls
            page_serve_calls += 1
            if page_serve_calls == 1:
                path.unlink(missing_ok=True)
                raise FileNotFoundError(str(path))
            return real_serve(path, **kwargs)

        monkeypatch.setattr(routes_mod, "_serve_file", _flaky_serve_raise)
        resp_page = dispatch(b, "GET", page_url(pdf_ref, page=1, dpi=50))
        assert resp_page is not None and resp_page.status == 200
        assert page_serve_calls == 2
        assert resp_page.to_bytes().startswith(b"\x89PNG\r\n\x1a\n")

        # 2. File unlinked before real _serve_file (which returns 404 on missing stat) -> retry succeeds with 200.
        page_stat_calls = 0

        def _flaky_serve_missing(path: Path, **kwargs: Any) -> Any:
            nonlocal page_stat_calls
            page_stat_calls += 1
            if page_stat_calls == 1:
                path.unlink(missing_ok=True)
            return real_serve(path, **kwargs)

        monkeypatch.setattr(routes_mod, "_serve_file", _flaky_serve_missing)
        resp_page2 = dispatch(b, "GET", page_url(pdf_ref, page=1, dpi=50))
        assert resp_page2 is not None and resp_page2.status == 200
        assert page_stat_calls == 2
        assert resp_page2.to_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_peaks_route_retries_once_on_file_not_found(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_cache_env(monkeypatch)
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: _usage(total=100_000_000, free=50_000_000))

    wav = _make_wav(tmp_path / "clip.wav", seconds=2.0)
    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_files("files", [wav], root=tmp_path)
        wav_ref = b["files"].rows()[0]["unit_ref"]

        # 1. First read_peaks_from_cache unlinks .bin & raises FileNotFoundError -> retry succeeds with 200.
        real_read_peaks = routes_mod.read_peaks_from_cache
        peaks_read_calls = 0

        def _flaky_read_peaks(path: Path, header: Any, target_bins: int) -> Any:
            nonlocal peaks_read_calls
            peaks_read_calls += 1
            if peaks_read_calls == 1:
                path.unlink(missing_ok=True)
                raise FileNotFoundError(str(path))
            return real_read_peaks(path, header, target_bins)

        monkeypatch.setattr(routes_mod, "read_peaks_from_cache", _flaky_read_peaks)
        resp_peaks = dispatch(b, "GET", peaks_url(wav_ref))
        assert resp_peaks is not None and resp_peaks.status == 200
        assert peaks_read_calls == 2
        assert json.loads(resp_peaks.to_bytes())["bins"] == 20
        monkeypatch.setattr(routes_mod, "read_peaks_from_cache", real_read_peaks)

        # 2. First Path.open inside read_peaks_from_cache unlinks .bin & raises FileNotFoundError -> retry succeeds.
        real_open = Path.open
        peaks_open_injected = False
        peaks_dir = (b.core.root / "cache" / "peaks").resolve()

        def _flaky_open(self: Path, *args: Any, **kwargs: Any) -> Any:
            nonlocal peaks_open_injected
            if not peaks_open_injected and self.name.endswith("_peaks.bin") and self.resolve().is_relative_to(peaks_dir):
                peaks_open_injected = True
                self.unlink(missing_ok=True)
                raise FileNotFoundError(str(self))
            return real_open(self, *args, **kwargs)

        cached_path, _ = b._ensure_peaks_cache(wav_ref)
        assert cached_path.is_file()

        def _read_with_flaky_open(path: Path, header: Any, target_bins: int) -> Any:
            with monkeypatch.context() as mp:
                mp.setattr(Path, "open", _flaky_open)
                return real_read_peaks(path, header, target_bins)

        monkeypatch.setattr(routes_mod, "read_peaks_from_cache", _read_with_flaky_open)
        resp_peaks2 = dispatch(b, "GET", peaks_url(wav_ref))
        assert resp_peaks2 is not None and resp_peaks2.status == 200
        assert peaks_open_injected
        assert json.loads(resp_peaks2.to_bytes())["bins"] == 20
        assert cached_path.is_file()


def test_max_bytes_amortizes_directory_walks_while_below_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_root = tmp_path / "bucket"
    pages = cache_root / "cache" / "pages"
    pages.mkdir(parents=True)

    monkeypatch.setenv("LACELEAF_CACHE_MAX_BYTES", "5000")
    monkeypatch.setenv("LACELEAF_CACHE_MIN_FREE_BYTES", "0")
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: _usage(total=10_000_000, free=9_000_000))

    scans = 0
    orig_scan = cache_mod._scan_cache_entries

    def _counting_scan(root: Path, exclude: Path | None):
        nonlocal scans
        scans += 1
        return orig_scan(root, exclude)

    monkeypatch.setattr(cache_mod, "_scan_cache_entries", _counting_scan)

    # First write establishes the baseline estimate (1 scan).
    f1 = pages / "aaaa_p1_d72.png"
    f1.write_bytes(b"a" * 1000)
    os.utime(f1, ns=(1_000_000_000, 1_000_000_000))
    assert cache_mod.maybe_evict(cache_root, exclude=f1) == 0
    assert scans == 1

    # Subsequent writes well below 5000 bytes skip directory walks completely.
    for i, name in enumerate(("bbbb_p1_d72.png", "cccc_p1_d72.png", "dddd_p1_d72.png"), start=2):
        p = pages / name
        p.write_bytes(b"x" * 1000)
        os.utime(p, ns=(1_000_000_000 * i, 1_000_000_000 * i))
        assert cache_mod.maybe_evict(cache_root, exclude=p) == 0
    assert scans == 1

    # Exceeding 5000 triggers a scan and evicts oldest entries down to low-water (4000).
    f5 = pages / "eeee_p1_d72.png"
    f5.write_bytes(b"e" * 1500)
    os.utime(f5, ns=(10_000_000_000, 10_000_000_000))
    evicted = cache_mod.maybe_evict(cache_root, exclude=f5)
    assert scans == 2
    assert evicted >= 2
    assert f5.is_file()
