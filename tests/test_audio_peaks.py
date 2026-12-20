"""Tests for waveform peak DSP (`laceleaf.media.peaks`), TPK1 multi-res cache, `Bucket.render_peaks()`, concurrency, and GC."""
from __future__ import annotations

import array
import ast
import math
import pydoc
import struct
import threading
import types
import wave
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import av
import numpy as np
import pytest

import laceleaf
import laceleaf_tools
from laceleaf.media import peaks as peaks_mod
from laceleaf.storage import disk_cache as cache_mod
from laceleaf.storage.shards import object_path, objects


def _write_wav(
    path: Path,
    samples: np.ndarray,
    *,
    rate: int = 8000,
    channels: int = 1,
) -> Path:
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = np.round(clipped * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(pcm.tobytes())
    return path


def _make_tone_bursts_wav(path: Path, *, rate: int = 8000, channels: int = 1, freq: float = 440.0) -> Path:
    """4.0 s WAV: [0-1s silence, 1-2s tone @ 0.8, 2-3s silence, 3-4s tone @ 0.4]."""
    t = np.arange(rate, dtype=np.float64) / rate
    silence = np.zeros(rate, dtype=np.float64)
    loud = 0.8 * np.sin(2.0 * math.pi * freq * t)
    medium = 0.4 * np.sin(2.0 * math.pi * freq * t)
    mono = np.concatenate([silence, loud, silence, medium])
    if channels == 1:
        return _write_wav(path, mono, rate=rate, channels=1)
    stereo = np.stack([mono, mono], axis=1).reshape(-1)
    return _write_wav(path, stereo, rate=rate, channels=2)


def _make_m4a_aac(path: Path, *, rate: int = 44100) -> Path:
    """2.0 s stereo AAC .m4a (fltp decoder path): 0-1s silence, 1-2s 440Hz @ 0.8."""
    t = np.arange(rate, dtype=np.float32) / rate
    mono = np.concatenate([np.zeros(rate, dtype=np.float32), 0.8 * np.sin(2.0 * math.pi * 440.0 * t).astype(np.float32)])
    with av.open(str(path), mode="w", format="ipod") as container:
        stream = container.add_stream("aac", rate=rate)
        stream.layout = "stereo"
        chunk = 1024
        for start in range(0, len(mono), chunk):
            seg = mono[start : start + chunk]
            planar = np.stack([seg, seg], axis=0)
            frame = av.AudioFrame.from_ndarray(planar, format="fltp", layout="stereo")
            frame.sample_rate = rate
            frame.pts = start
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)
    return path


def _make_silent_video_mp4(path: Path) -> Path:
    """1.0 s video-only .mp4 with no audio stream."""
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=4)
        stream.width = 16
        stream.height = 16
        stream.pix_fmt = "yuv420p"
        rgb = np.zeros((16, 16, 3), dtype=np.uint8)
        for idx in range(4):
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            frame.pts = idx
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)
    return path


def test_render_peaks_default_rate_wav_bursts_and_sha_keying(tmp_path: Path) -> None:
    wav_4s = _make_tone_bursts_wav(tmp_path / "bursts.wav", rate=8000)
    t2 = np.arange(16000, dtype=np.float64) / 8000.0
    wav_2s = _write_wav(tmp_path / "two_sec.wav", 0.6 * np.sin(2.0 * math.pi * 440.0 * t2), rate=8000)

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_files("files", [wav_4s, wav_2s], root=tmp_path)
        by_file = {r["file"]: r for r in b["files"].rows()}
        cache_dir = b.core.root / "cache" / "peaks"

        d2 = b.render_peaks(by_file["two_sec.wav"]["unit_ref"])
        assert d2["duration"] == 2.0 and d2["bins"] == 20 and len(d2["peaks"]) == 20

        d4 = b.render_peaks(by_file["bursts.wav"]["unit_ref"])
        assert d4["duration"] == 4.0 and d4["bins"] == 40
        peaks = d4["peaks"]
        assert isinstance(peaks, list) and len(peaks) == 40
        assert all(isinstance(v, float) and math.isfinite(v) and 0.0 <= v <= 1.0 for v in peaks)

        # Single binary file per audio SHA under cache/peaks/.
        cached_names = sorted(p.name for p in objects(cache_dir))
        assert cached_names == sorted(
            [
                f"{by_file['two_sec.wav']['sha256']}_peaks.bin",
                f"{by_file['bursts.wav']['sha256']}_peaks.bin",
            ]
        )

        # Quarters correspond to [0-1s silence, 1-2s loud (0.8), 2-3s silence, 3-4s medium (0.4)].
        q1, q2, q3, q4 = peaks[1:9], peaks[11:19], peaks[21:29], peaks[31:39]
        assert max(q1) == 0.0
        assert max(q3) == 0.0
        assert sum(q2) / len(q2) > 0.9
        assert 0.4 < sum(q4) / len(q4) < 0.6


def test_render_peaks_stereo_wav_m4a_aac_and_overrides_reuse_single_bin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stereo_wav = _make_tone_bursts_wav(tmp_path / "stereo.wav", rate=16000, channels=2)
    m4a = _make_m4a_aac(tmp_path / "hearing.m4a", rate=44100)

    calls = 0
    real_env = peaks_mod.compute_audio_envelope

    def counted_env(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        return real_env(*args, **kwargs)

    monkeypatch.setattr(peaks_mod, "compute_audio_envelope", counted_env)

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_files("files", [stereo_wav, m4a], root=tmp_path)
        by_file = {r["file"]: r for r in b["files"].rows()}

        st_rate = b.render_peaks(by_file["stereo.wav"]["unit_ref"], per_second=25.0)
        aac_rate = b.render_peaks(by_file["hearing.m4a"]["unit_ref"], per_second=25.0)
        assert st_rate["bins"] == 100
        assert 48 <= aac_rate["bins"] <= 54
        assert calls == 2

        # Subsequent queries with different bins/per_second hit the existing single .bin file without re-decoding.
        st = b.render_peaks(by_file["stereo.wav"]["unit_ref"], bins=400)
        assert st["duration"] == 4.0 and st["bins"] == 400 and len(st["peaks"]) == 400
        assert max(st["peaks"][10:90]) == 0.0
        assert min(st["peaks"][110:190]) > 0.9

        aac = b.render_peaks(by_file["hearing.m4a"]["unit_ref"], bins=400)
        assert 1.95 <= aac["duration"] <= 2.15
        assert aac["bins"] == 400 and len(aac["peaks"]) == 400
        assert max(aac["peaks"][10:180]) < 0.05
        assert sum(aac["peaks"][220:380]) / 160 > 0.9
        assert calls == 2

        cache_dir = b.core.root / "cache" / "peaks"
        cached = sorted(p.name for p in objects(cache_dir))
        assert cached == sorted(
            [
                f"{by_file['stereo.wav']['sha256']}_peaks.bin",
                f"{by_file['hearing.m4a']['sha256']}_peaks.bin",
            ]
        )
        assert list(cache_dir.rglob("*.json")) == []


def test_render_peaks_all_silence_has_no_nan_or_div_zero(tmp_path: Path) -> None:
    silent = _write_wav(tmp_path / "silence.wav", np.zeros(16000, dtype=np.float64), rate=8000)

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_files("files", [silent], root=tmp_path)
        ref = b["files"].rows()[0]["unit_ref"]
        data = b.render_peaks(ref)
        assert data["duration"] == 2.0
        assert data["bins"] == 20
        assert data["peaks"] == [0.0] * 20


def test_render_peaks_very_short_audio_and_single_bin(tmp_path: Path) -> None:
    t = np.arange(400, dtype=np.float64) / 8000.0
    short_wav = _write_wav(tmp_path / "short.wav", 0.75 * np.sin(2.0 * math.pi * 440.0 * t), rate=8000)
    one_sample_wav = tmp_path / "one.wav"
    with wave.open(str(one_sample_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(8000)
        wf.writeframes(struct.pack("<h", 16000))

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_files("files", [short_wav, one_sample_wav], root=tmp_path)
        by_file = {r["file"]: r["unit_ref"] for r in b["files"].rows()}

        short_def = b.render_peaks(by_file["short.wav"])
        one_def = b.render_peaks(by_file["one.wav"])
        assert short_def == {"duration": 0.05, "bins": 1, "peaks": [1.0]}
        assert one_def["bins"] == 1 and one_def["peaks"] == [1.0]

        short_400 = b.render_peaks(by_file["short.wav"], bins=400)
        one_400 = b.render_peaks(by_file["one.wav"], bins=400)
        assert short_400["bins"] == 400 and len(short_400["peaks"]) == 400 and max(short_400["peaks"]) == 1.0
        assert one_400["bins"] == 400 and one_400["peaks"] == [1.0] * 400

        short_1 = b.render_peaks(by_file["short.wav"], bins=1)
        assert short_1["bins"] == 1 and short_1["peaks"] == [1.0]


def test_render_peaks_errors_on_video_without_audio_and_non_media(tmp_path: Path) -> None:
    video_only = _make_silent_video_mp4(tmp_path / "silent_video.mp4")
    note = tmp_path / "notes.txt"
    note.write_text("agenda item 1\n", encoding="utf-8")

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_files("files", [video_only, note], root=tmp_path)
        by_file = {r["file"]: r["unit_ref"] for r in b["files"].rows()}

        with pytest.raises(laceleaf.LaceleafError) as exc_vid:
            b.render_peaks(by_file["silent_video.mp4"], bins=100)
        assert exc_vid.value.code == "no_audio"

        with pytest.raises(laceleaf.LaceleafError) as exc_txt:
            b.render_peaks(by_file["notes.txt"])
        assert exc_txt.value.code in ("no_audio", "unreadable_media")

        for bad_ref in ("", None, 123):
            with pytest.raises(laceleaf.LaceleafError) as exc_ref:
                b.render_peaks(bad_ref)  # type: ignore[arg-type]
            assert exc_ref.value.code == "invalid_argument"


@pytest.mark.parametrize("bad_bins", [0, -5, True, False, 100.0, "100", 200_001, 1_000_000])
def test_validate_peak_options_invalid_bins(bad_bins: Any) -> None:
    with pytest.raises(laceleaf.LaceleafError) as exc:
        peaks_mod.validate_peak_options(bad_bins)
    assert exc.value.code == "invalid_argument"


@pytest.mark.parametrize(
    "bad_rate",
    [0, 0.0, 0.05, -1.0, 100.1, float("nan"), float("inf"), float("-inf"), True, False, "10", None],
)
def test_validate_peak_options_invalid_per_second(bad_rate: Any) -> None:
    with pytest.raises(laceleaf.LaceleafError) as exc:
        peaks_mod.validate_peak_options(None, bad_rate)
    assert exc.value.code == "invalid_argument"

    with pytest.raises(laceleaf.LaceleafError) as exc_both:
        peaks_mod.validate_peak_options(100, bad_rate)
    assert exc_both.value.code == "invalid_argument"


def test_render_peaks_concurrent_mixed_cold_requests_single_decode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wav = _make_tone_bursts_wav(tmp_path / "race.wav", rate=8000)

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_files("files", [wav], root=tmp_path)
        ref = b["files"].rows()[0]["unit_ref"]

        calls = 0
        calls_lock = threading.Lock()
        entered = threading.Event()
        release = threading.Event()
        real_env = peaks_mod.compute_audio_envelope

        def slow_env(*args: Any, **kwargs: Any) -> Any:
            nonlocal calls
            with calls_lock:
                calls += 1
            entered.set()
            release.wait(timeout=5.0)
            return real_env(*args, **kwargs)

        monkeypatch.setattr(peaks_mod, "compute_audio_envelope", slow_env)

        results: dict[str, dict[str, Any]] = {}
        errors: list[BaseException] = []

        def worker(tag: str, **kwargs: Any) -> None:
            try:
                results[tag] = b.render_peaks(ref, **kwargs)
            except BaseException as exc:
                errors.append(exc)

        t1 = threading.Thread(target=worker, args=("b100",), kwargs={"bins": 100})
        t2 = threading.Thread(target=worker, args=("r10",), kwargs={"per_second": 10.0})
        t3 = threading.Thread(target=worker, args=("b64",), kwargs={"bins": 64})
        t1.start()
        assert entered.wait(timeout=5.0)
        t2.start()
        t3.start()
        # Give t2/t3 time to block on the per-audio-file lock before letting t1 finish.
        threading.Event().wait(0.05)
        release.set()
        for t in (t1, t2, t3):
            t.join(timeout=10.0)

        assert not errors
        assert calls == 1
        assert results["b100"]["bins"] == 100 and len(results["b100"]["peaks"]) == 100
        assert results["r10"]["bins"] == 40 and len(results["r10"]["peaks"]) == 40
        assert results["b64"]["bins"] == 64 and len(results["b64"]["peaks"]) == 64
        assert len(list(objects(b.core.root / "cache" / "peaks"))) == 1


def test_tpk1_pyramid_levels_selection_and_math_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 163.84 s at 8000 Hz -> 16384 10ms windows -> 4 levels: 16384 -> 4096 -> 1024 -> 256.
    rate = 8000
    n_samples = 16384 * 80
    t = np.arange(n_samples, dtype=np.float64) / rate
    # Vary amplitude smoothly + step bursts so RMS across windows is non-trivial.
    amp = np.where((t % 2.0) < 0.5, 0.0, np.where((t % 4.0) < 2.0, 0.85, 0.35))
    samples = amp * np.sin(2.0 * math.pi * 440.0 * t)
    wav = _write_wav(tmp_path / "long_163s.wav", samples, rate=rate)

    calls = 0
    real_env = peaks_mod.compute_audio_envelope

    def counted_env(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        return real_env(*args, **kwargs)

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_files("files", [wav], root=tmp_path)
        row = b["files"].rows()[0]
        ref = row["unit_ref"]

        monkeypatch.setattr(peaks_mod, "compute_audio_envelope", counted_env)
        first = b.render_peaks(ref, bins=64)
        assert calls == 1

        bin_path = object_path(b.core.root / "cache" / "peaks", f"{row['sha256']}_peaks.bin")
        assert bin_path.is_file()
        raw = bin_path.read_bytes()
        magic, version, num_levels, raw_dur, base_group, flags = struct.unpack_from("<4sHHdII", raw, 0)
        assert magic == b"TPK1"
        assert version == 1
        assert num_levels == 4
        assert raw_dur == pytest.approx(163.84, abs=1e-9)
        assert base_group == 1
        assert flags == 0

        header = peaks_mod._read_peaks_header(bin_path)
        assert header is not None
        assert [c for c, _ in header.levels] == [16384, 4096, 1024, 256]
        assert len(raw) == 24 + 4 * 8 + sum(c * 4 for c, _ in header.levels)

        # Level selection picks coarsest exact divisor, else Level 0.
        assert peaks_mod._select_level(header.levels, 64) == header.levels[3]
        assert peaks_mod._select_level(header.levels, 256) == header.levels[3]
        assert peaks_mod._select_level(header.levels, 512) == header.levels[2]
        assert peaks_mod._select_level(header.levels, 2048) == header.levels[1]
        assert peaks_mod._select_level(header.levels, 100) == header.levels[0]
        assert peaks_mod._select_level(header.levels, 20000) == header.levels[0]

        # Math parity vs direct compute_audio_peaks across all levels, non-divisors, upsampling, and per_second.
        monkeypatch.setattr(peaks_mod, "compute_audio_envelope", real_env)
        expected_map = {
            ("bins", 16): peaks_mod.compute_audio_peaks(wav, bins=16),
            ("bins", 64): peaks_mod.compute_audio_peaks(wav, bins=64),
            ("bins", 256): peaks_mod.compute_audio_peaks(wav, bins=256),
            ("bins", 512): peaks_mod.compute_audio_peaks(wav, bins=512),
            ("bins", 1024): peaks_mod.compute_audio_peaks(wav, bins=1024),
            ("bins", 2048): peaks_mod.compute_audio_peaks(wav, bins=2048),
            ("bins", 100): peaks_mod.compute_audio_peaks(wav, bins=100),
            ("bins", 20000): peaks_mod.compute_audio_peaks(wav, bins=20000),
            ("rate", 10.0): peaks_mod.compute_audio_peaks(wav, per_second=10.0),
            ("rate", 25.0): peaks_mod.compute_audio_peaks(wav, per_second=25.0),
        }

        monkeypatch.setattr(peaks_mod, "compute_audio_envelope", counted_env)
        assert first == {
            "duration": expected_map[("bins", 64)][0],  # type: ignore[index]
            "bins": 64,
            "peaks": expected_map[("bins", 64)][1],  # type: ignore[index]
        }
        for (kind, val), expected in expected_map.items():
            assert expected is not None
            got = b.render_peaks(ref, bins=int(val)) if kind == "bins" else b.render_peaks(ref, per_second=float(val))
            assert got == {"duration": expected[0], "bins": len(expected[1]), "peaks": expected[1]}
        assert calls == 1


def test_tpk1_corrupt_and_truncated_files_recompute_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wav = _make_tone_bursts_wav(tmp_path / "corrupt.wav", rate=8000)

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_files("files", [wav], root=tmp_path)
        row = b["files"].rows()[0]
        ref = row["unit_ref"]
        bin_path = object_path(b.core.root / "cache" / "peaks", f"{row['sha256']}_peaks.bin")

        good = b.render_peaks(ref, bins=40)
        valid_bytes = bin_path.read_bytes()

        calls = 0
        real_env = peaks_mod.compute_audio_envelope

        def counted_env(*args: Any, **kwargs: Any) -> Any:
            nonlocal calls
            calls += 1
            return real_env(*args, **kwargs)

        monkeypatch.setattr(peaks_mod, "compute_audio_envelope", counted_env)

        bad_payloads = [
            b"",
            b"NOPE" + valid_bytes[4:],
            struct.pack("<4sHHdII", b"TPK1", 2, 1, 4.0, 1, 0) + valid_bytes[24:],
            valid_bytes[:-1],
            valid_bytes[:20],
            valid_bytes + b"\x00\x00\x00\x00",
        ]
        for idx, corrupt in enumerate(bad_payloads, start=1):
            bin_path.write_bytes(corrupt)
            recovered = b.render_peaks(ref, bins=40)
            assert recovered == good
            assert calls == idx
            assert peaks_mod._read_peaks_header(bin_path) is not None


def test_render_peaks_gc_reclaims_orphans_and_keeps_live_and_snapshots(tmp_path: Path) -> None:
    gone_wav = _make_tone_bursts_wav(tmp_path / "gone.wav", rate=8000, freq=440.0)
    keep_wav = _make_tone_bursts_wav(tmp_path / "keep.wav", rate=8000, freq=660.0)

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_files("files", [gone_wav, keep_wav], root=tmp_path)
        rows = {r["file"]: r for r in b["files"].rows()}
        cache_dir = b.core.root / "cache" / "peaks"

        b.render_peaks(rows["gone.wav"]["unit_ref"])
        b.render_peaks(rows["gone.wav"]["unit_ref"], bins=50)
        b.render_peaks(rows["keep.wav"]["unit_ref"])

        gone_bin = object_path(cache_dir, f"{rows['gone.wav']['sha256']}_peaks.bin")
        keep_bin = object_path(cache_dir, f"{rows['keep.wav']['sha256']}_peaks.bin")
        # Also test that reclaim._unlink_unreferenced_cache cleans up 64-hex <sha>.<ext> orphans.
        bare_orphan = object_path(cache_dir, f"{'a' * 64}.bin")
        bare_orphan.parent.mkdir(parents=True, exist_ok=True)
        bare_orphan.write_bytes(b"orphan")
        assert gone_bin.is_file() and keep_bin.is_file() and bare_orphan.is_file()

        # Snapshot holds gone.wav alive -> b.gc() must preserve its cached peaks while cleaning bare_orphan.
        b.snapshot("with_gone")
        b.drop_files("files", ["gone.wav"])
        b.gc()
        assert gone_bin.is_file() and keep_bin.is_file()
        assert not bare_orphan.exists()

        # Dropping the snapshot makes gone.wav's blob and cached peaks reclaimable while keep.wav stays.
        b.drop_snapshot("with_gone")
        summary = b.gc()
        assert summary.blobs == 1
        assert not gone_bin.exists()
        assert keep_bin.is_file()


def test_render_peaks_fallback_key_without_managed_blob_sha(tmp_path: Path) -> None:
    wav = _make_tone_bursts_wav(tmp_path / "external.wav", rate=8000)
    out1, hdr1 = peaks_mod.ensure_peaks_cache(tmp_path / "bucket", wav, sha=None)
    assert out1.is_file() and out1.name.endswith("_peaks.bin")
    assert len(out1.name.split("_", 1)[0]) == 64
    out2, hdr2 = peaks_mod.ensure_peaks_cache(tmp_path / "bucket", wav, sha=None)
    assert out2 == out1 and hdr2.duration == hdr1.duration


def test_compute_audio_peaks_rate_zero_with_decoded_frames_does_not_return_no_audio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wav = _make_tone_bursts_wav(tmp_path / "rate0.wav", rate=8000)

    def _fake_container(container_dur: int | None) -> Any:
        stream = types.SimpleNamespace(type="audio", rate=0, duration=None, time_base=None)
        return types.SimpleNamespace(streams=[stream], duration=container_dur)

    def _fake_iter(_container: Any, _stream: Any, _av: Any) -> Any:
        yield np.full(1600, 0.5, dtype=np.float32), 0

    monkeypatch.setattr(peaks_mod, "_iter_mono_float32", _fake_iter)

    # 1. With fallback_duration: succeeds using fallback_duration instead of returning None.
    @contextmanager
    def _open_no_dur(_path: Path) -> Any:
        yield _fake_container(None)

    monkeypatch.setattr(peaks_mod, "open_av_stream", _open_no_dur)
    res_fb = peaks_mod.compute_audio_peaks(wav, bins=4, fallback_duration=1.5)
    assert res_fb is not None
    assert res_fb[0] == 1.5 and len(res_fb[1]) == 4

    # 2. With container duration and no fallback_duration: succeeds using container duration.
    @contextmanager
    def _open_with_dur(_path: Path) -> Any:
        yield _fake_container(int(2.0 * av.time_base))

    monkeypatch.setattr(peaks_mod, "open_av_stream", _open_with_dur)
    res_cont = peaks_mod.compute_audio_peaks(wav, bins=4)
    assert res_cont is not None
    assert res_cont[0] == 2.0 and len(res_cont[1]) == 4

    # 3. With neither rate, fallback_duration, nor container duration: raises unreadable_media (never None / no_audio).
    monkeypatch.setattr(peaks_mod, "open_av_stream", _open_no_dur)
    with pytest.raises(laceleaf.LaceleafError) as exc:
        peaks_mod.compute_audio_peaks(wav, bins=4)
    assert exc.value.code == "unreadable_media"


def test_reduce_and_normalize_peaks_edge_cases() -> None:
    # 1. Brief burst (<1% non-zero bins): p99 is 0.0, fallback to max preserves the burst.
    sparse = np.zeros(1000, dtype=np.float32)
    sparse[500:503] = 0.75
    norm = peaks_mod._reduce_and_normalize_peaks(sparse, 1000)
    assert norm[501] == 1.0 and norm[0] == 0.0

    # 2. NaN / Inf values are sanitized to 0.0 before reduction.
    dirty = np.array([0.0, float("nan"), float("inf"), 0.5, 1.0], dtype=np.float32)
    clean = peaks_mod._reduce_and_normalize_peaks(dirty, 5)
    assert all(math.isfinite(v) and 0.0 <= v <= 1.0 for v in clean)
    assert clean[1] == 0.0 and clean[2] == 0.0 and clean[4] == 1.0

    # 3. Downsampling computes RMS per bin accurately across silence and loud halves.
    two_halves = np.concatenate([np.zeros(400, dtype=np.float32), np.full(400, 0.8, dtype=np.float32)])
    assert peaks_mod._reduce_and_normalize_peaks(two_halves, 4) == [0.0, 0.0, 1.0, 1.0]

    # 4. Upsampling from 1 value produces flat normalized array.
    assert peaks_mod._reduce_and_normalize_peaks(np.array([0.5], dtype=np.float32), 5) == [1.0] * 5


def test_audio_peaks_removed_from_laceleaf_tools_and_import_boundaries() -> None:
    assert not hasattr(laceleaf_tools, "audio_peaks")
    assert "audio_peaks" not in laceleaf_tools.__all__
    tools_doc = pydoc.render_doc(laceleaf_tools)
    assert len(tools_doc.splitlines()) < 600
    assert "audio_peaks" not in tools_doc

    # Neither laceleaf.media.formats, laceleaf.media.peaks, nor laceleaf.storage.disk_cache has a top-level numpy or laceleaf_tools import.
    for mod_path in (Path(laceleaf.media.formats.__file__), Path(peaks_mod.__file__), Path(cache_mod.__file__)):
        tree = ast.parse(mod_path.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.Import):
                names = [alias.name.split(".", 1)[0] for alias in node.names]
                assert "numpy" not in names and "laceleaf_tools" not in names
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".", 1)[0]
                assert top not in ("numpy", "laceleaf_tools")


def test_bounded_envelope_matches_grouped_rms_and_stays_small() -> None:
    rng = np.random.default_rng(7)
    values = rng.random(1001).astype(np.float32)
    env = peaks_mod._BoundedEnvelope(np, max_len=16)
    start = 0
    for size in (1, 7, 30, 3, 200, 13, 400, 347):  # uneven chunks, like decoder drains
        chunk = array.array("f", values[start : start + size].tobytes())
        env.add(chunk)
        assert len(env) <= 16 + 1
        start += size
    assert start == len(values)
    got = env.finish()
    group = env._group
    whole = len(values) - len(values) % group
    want = np.sqrt(np.mean(np.square(values[:whole].astype(np.float64)).reshape(-1, group), axis=1))
    if whole < len(values):
        want = np.append(want, np.sqrt(np.mean(np.square(values[whole:].astype(np.float64)))))
    assert group > 1
    np.testing.assert_allclose(got, want, rtol=1e-5)


def test_long_media_peaks_match_with_a_small_envelope(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    wav = _make_tone_bursts_wav(tmp_path / "bursts.wav")
    full = peaks_mod.compute_audio_peaks(wav, bins=40)
    # 4 s is 400 windows; a 400 cap folds them to 200 entries, so each of the 40 bins still covers whole entries.
    monkeypatch.setattr(peaks_mod, "_ENVELOPE_MAX_LEN", 400)
    small = peaks_mod.compute_audio_peaks(wav, bins=40)
    assert full is not None and small is not None
    assert small[0] == full[0]
    np.testing.assert_allclose(small[1], full[1], atol=0.002)
