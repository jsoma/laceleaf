"""Tests for `ui.peaks_url` and the cached `GET/HEAD /laceleaf/peaks/<unit_ref>` route."""
from __future__ import annotations

import asyncio
import http.client
import json
import math
import threading
import wave
from collections.abc import Mapping
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import quote

import av
import numpy as np
import pytest

import laceleaf
from laceleaf import ui
from laceleaf.media import peaks as peaks_mod
from laceleaf.storage.shards import objects
from laceleaf.ui import asgi_app, dispatch, handle_http, peaks_url, wsgi_app


def _hdrs(resp: Any) -> dict[str, str]:
    return {k.lower(): v for k, v in resp.headers}


def _make_tone_bursts_wav(path: Path, *, rate: int = 8000, freq: float = 440.0) -> Path:
    """4.0 s WAV: [0-1s silence, 1-2s tone @ 0.8, 2-3s silence, 3-4s tone @ 0.4]."""
    t = np.arange(rate, dtype=np.float64) / rate
    mono = np.concatenate(
        [
            np.zeros(rate, dtype=np.float64),
            0.8 * np.sin(2.0 * math.pi * freq * t),
            np.zeros(rate, dtype=np.float64),
            0.4 * np.sin(2.0 * math.pi * freq * t),
        ]
    )
    pcm = np.round(np.clip(mono, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(pcm.tobytes())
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


def test_peaks_url_building_and_validation() -> None:
    assert "peaks_url" in ui.__all__
    assert peaks_url("files:1") == "/laceleaf/peaks/files%3A1"
    assert peaks_url("files:1", per_second=None) == "/laceleaf/peaks/files%3A1"
    assert peaks_url("files:1", per_second=10.0) == "/laceleaf/peaks/files%3A1"
    assert peaks_url("files:1", per_second=10) == "/laceleaf/peaks/files%3A1"

    assert peaks_url("files:1", bins=400) == "/laceleaf/peaks/files%3A1?bins=400"
    assert peaks_url("files:1", bins=1) == "/laceleaf/peaks/files%3A1?bins=1"
    assert peaks_url("files:1", bins=200_000) == "/laceleaf/peaks/files%3A1?bins=200000"
    assert peaks_url("files:1", bins=400, per_second=20.0) == "/laceleaf/peaks/files%3A1?bins=400"

    assert peaks_url("files:1", per_second=20.0) == "/laceleaf/peaks/files%3A1?per_second=20"
    assert peaks_url("files:1", per_second=2.5) == "/laceleaf/peaks/files%3A1?per_second=2.5"
    assert peaks_url("files:1", per_second=0.1) == "/laceleaf/peaks/files%3A1?per_second=0.1"
    assert peaks_url("files:1", per_second=100.0) == "/laceleaf/peaks/files%3A1?per_second=100"

    special = "files:1/2#part %3"
    assert peaks_url(special, prefix="/app/laceleaf/") == "/app/laceleaf/peaks/files%3A1%2F2%23part%20%253"
    assert peaks_url(special, prefix="/") == "/peaks/files%3A1%2F2%23part%20%253"
    assert peaks_url("files:1", prefix="///") == "/peaks/files%3A1"

    for bad_ref in ("", None, 123):
        with pytest.raises(laceleaf.LaceleafError) as exc:
            peaks_url(bad_ref)  # type: ignore[arg-type]
        assert exc.value.code == "invalid_argument"

    for bad_bins in (0, -5, True, False, 100.0, "100", 200_001):
        with pytest.raises(laceleaf.LaceleafError) as exc:
            peaks_url("files:1", bins=bad_bins)  # type: ignore[arg-type]
        assert exc.value.code == "invalid_argument"

    for bad_rate in (0, 0.0, 0.05, -1.0, 100.1, float("nan"), float("inf"), float("-inf"), True, False, "10"):
        with pytest.raises(laceleaf.LaceleafError) as exc:
            peaks_url("files:1", per_second=bad_rate)  # type: ignore[arg-type]
        assert exc.value.code == "invalid_argument"
        with pytest.raises(laceleaf.LaceleafError) as exc_both:
            peaks_url("files:1", bins=100, per_second=bad_rate)  # type: ignore[arg-type]
        assert exc_both.value.code == "invalid_argument"


def test_peaks_route_matches_compute_peaks_caches_and_serves_etag_and_head(
    tmp_path: Path, b: laceleaf.Bucket, monkeypatch: pytest.MonkeyPatch
) -> None:
    wav = _make_tone_bursts_wav(tmp_path / "bursts.wav", rate=8000)
    b.add_files("files", [wav], root=tmp_path, copy=True)
    wav_row = b["files"].rows()[0]
    wav_ref = wav_row["unit_ref"]

    computed_default = peaks_mod.compute_audio_peaks(wav)
    assert computed_default is not None
    expected_duration, expected_peaks = computed_default

    calls = 0
    real_env = peaks_mod.compute_audio_envelope

    def counted_env(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        return real_env(*args, **kwargs)

    monkeypatch.setattr(peaks_mod, "compute_audio_envelope", counted_env)

    url = peaks_url(wav_ref)
    resp1 = dispatch(b, "GET", url)
    assert resp1 is not None and resp1.status == 200
    assert calls == 1
    h1 = _hdrs(resp1)
    assert h1["content-type"] == "application/json; charset=utf-8"
    assert h1["cache-control"] == "private, max-age=3600"
    assert h1["x-content-type-options"] == "nosniff"
    assert "accept-ranges" not in h1
    body1 = resp1.to_bytes()
    assert int(h1["content-length"]) == len(body1)

    payload1 = json.loads(body1)
    assert payload1 == {
        "duration": expected_duration,
        "bins": len(expected_peaks),
        "peaks": expected_peaks,
    }

    cache_dir = b.core.root / "cache" / "peaks"
    cached_files = sorted(p.name for p in objects(cache_dir))
    assert cached_files == [f"{wav_row['sha256']}_peaks.bin"]

    # Second GET and explicit default per_second=10.0 hit disk cache without recomputing.
    resp2 = dispatch(b, "GET", url)
    assert resp2 is not None and resp2.status == 200 and resp2.to_bytes() == body1
    assert _hdrs(resp2)["etag"] == h1["etag"]
    resp_default = dispatch(b, "GET", f"/laceleaf/peaks/{quote(wav_ref, safe='')}", "per_second=10.0")
    assert resp_default is not None and resp_default.status == 200
    assert calls == 1

    # Conditional 304 checks ETag BEFORE reading/reducing level arrays and does not recompute.
    from laceleaf.ui import routes as routes_mod

    def fail_read(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("304 should not read or reduce peaks arrays")

    monkeypatch.setattr(routes_mod, "read_peaks_from_cache", fail_read)
    resp_304 = dispatch(b, "GET", url, headers={"If-None-Match": h1["etag"]})
    assert resp_304 is not None and resp_304.status == 304 and resp_304.to_bytes() == b""
    assert _hdrs(resp_304)["etag"] == h1["etag"]

    monkeypatch.undo()
    monkeypatch.setattr(peaks_mod, "compute_audio_envelope", counted_env)

    # HEAD returns exact Content-Length and ETag without recomputing.
    resp_head = dispatch(b, "HEAD", url)
    assert resp_head is not None and resp_head.status == 200
    assert resp_head.file_path is None and resp_head.to_bytes() == b""
    assert _hdrs(resp_head)["content-length"] == h1["content-length"]
    assert _hdrs(resp_head)["etag"] == h1["etag"]
    assert calls == 1


def test_peaks_route_query_params_share_single_cache_file_and_decode_once(
    tmp_path: Path, b: laceleaf.Bucket, monkeypatch: pytest.MonkeyPatch
) -> None:
    wav = _make_tone_bursts_wav(tmp_path / "bursts.wav", rate=8000)
    b.add_files("files", [wav], root=tmp_path, copy=True)
    wav_row = b["files"].rows()[0]
    wav_ref = wav_row["unit_ref"]

    computed_100 = peaks_mod.compute_audio_peaks(wav, bins=100)
    assert computed_100 is not None
    expected_100_duration, expected_100_peaks = computed_100

    calls = 0
    real_env = peaks_mod.compute_audio_envelope

    def counted_env(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        return real_env(*args, **kwargs)

    monkeypatch.setattr(peaks_mod, "compute_audio_envelope", counted_env)
    cache_dir = b.core.root / "cache" / "peaks"

    # Default entry -> 40 bins, 1 decode.
    r_def = dispatch(b, "GET", peaks_url(wav_ref))
    assert r_def is not None and r_def.status == 200 and json.loads(r_def.to_bytes())["bins"] == 40
    assert calls == 1

    # ?bins=100 reuses the single cached .bin file with 0 extra decodes and has a distinct ETag.
    r_bins = dispatch(b, "GET", peaks_url(wav_ref, bins=100))
    assert r_bins is not None and r_bins.status == 200
    assert calls == 1
    assert _hdrs(r_bins)["etag"] != _hdrs(r_def)["etag"]
    assert json.loads(r_bins.to_bytes()) == {
        "duration": expected_100_duration,
        "bins": len(expected_100_peaks),
        "peaks": expected_100_peaks,
    }

    # bins= overrides per_second=, returning identical ETag and payload without decoding.
    r_bins_dup = dispatch(b, "GET", f"/laceleaf/peaks/{quote(wav_ref, safe='')}", "bins=100&per_second=25")
    assert r_bins_dup is not None and r_bins_dup.status == 200
    assert _hdrs(r_bins_dup)["etag"] == _hdrs(r_bins)["etag"]
    assert calls == 1

    # ?per_second=25 (4.0s * 25 = 100 bins) reuses the same single .bin file without decoding.
    r_rate = dispatch(b, "GET", peaks_url(wav_ref, per_second=25.0))
    assert r_rate is not None and r_rate.status == 200
    assert calls == 1
    payload_rate = json.loads(r_rate.to_bytes())
    assert payload_rate["duration"] == 4.0 and payload_rate["bins"] == 100 and len(payload_rate["peaks"]) == 100
    assert _hdrs(r_rate)["etag"] == _hdrs(r_bins)["etag"]

    # Default ETag does NOT 304 on ?bins=100, and ?bins=100 ETag does 304 on ?bins=100.
    r_miss = dispatch(b, "GET", peaks_url(wav_ref, bins=100), headers={"If-None-Match": _hdrs(r_def)["etag"]})
    assert r_miss is not None and r_miss.status == 200
    r_hit = dispatch(b, "GET", peaks_url(wav_ref, bins=100), headers={"If-None-Match": _hdrs(r_bins)["etag"]})
    assert r_hit is not None and r_hit.status == 304

    assert sorted(p.name for p in objects(cache_dir)) == [f"{wav_row['sha256']}_peaks.bin"]
    assert list(cache_dir.rglob("*.json")) == []


def test_peaks_route_errors_non_audio_and_gone(tmp_path: Path, b: laceleaf.Bucket) -> None:
    wav = _make_tone_bursts_wav(tmp_path / "clip.wav", rate=8000)
    txt = tmp_path / "notes.txt"
    txt.write_text("agenda item 1\n", encoding="utf-8")
    vid = _make_silent_video_mp4(tmp_path / "silent_video.mp4")

    b.add_files("files", [wav, txt, vid], root=tmp_path, copy=True)
    rows = {r["file"]: r["unit_ref"] for r in b["files"].rows()}

    # Unknown and empty unit_ref -> 404; POST -> 405.
    missing = dispatch(b, "GET", "/laceleaf/peaks/files%3A999")
    assert missing is not None and missing.status == 404
    assert json.loads(missing.to_bytes())["error"]["code"] == "not_found"

    empty = dispatch(b, "GET", "/laceleaf/peaks/")
    assert empty is not None and empty.status == 404
    assert json.loads(empty.to_bytes())["error"]["code"] == "not_found"

    post = dispatch(b, "POST", peaks_url(rows["clip.wav"]))
    assert post is not None and post.status == 405 and _hdrs(post)["allow"] == "GET, HEAD"

    # Invalid query params -> 400.
    wav_path = f"/laceleaf/peaks/{quote(rows['clip.wav'], safe='')}"
    for bad_q in (
        "bins=0",
        "bins=-1",
        "bins=200001",
        "bins=abc",
        "bins=10.5",
        "per_second=abc",
        "per_second=0",
        "per_second=0.05",
        "per_second=100.1",
        "per_second=nan",
        "per_second=inf",
        "per_second=-inf",
        "bins=50&per_second=abc",
    ):
        bad = dispatch(b, "GET", wav_path, bad_q)
        assert bad is not None and bad.status == 400, f"expected 400 for {bad_q!r}, got {bad}"
        assert json.loads(bad.to_bytes())["error"]["code"] == "invalid_argument"

    # Plain .txt file -> clean 4xx (never 500) and video-only .mp4 -> 422 no_audio.
    txt_resp = dispatch(b, "GET", peaks_url(rows["notes.txt"]))
    assert txt_resp is not None and 400 <= txt_resp.status < 500
    assert json.loads(txt_resp.to_bytes())["error"]["code"] in ("no_audio", "unreadable_media")

    vid_resp = dispatch(b, "GET", peaks_url(rows["silent_video.mp4"]))
    assert vid_resp is not None and vid_resp.status == 422
    assert json.loads(vid_resp.to_bytes())["error"]["code"] == "no_audio"

    cache_dir = b.core.root / "cache" / "peaks"
    assert not cache_dir.exists() or list(objects(cache_dir)) == []

    # Unlinked copy=False audio with distinct content -> 410 gone.
    linked_dir = tmp_path / "linked"
    linked_dir.mkdir()
    linked_wav = _make_tone_bursts_wav(linked_dir / "temp.wav", rate=8000, freq=660.0)
    b.add_files("linked", [linked_wav], root=linked_dir, copy=False)
    linked_ref = b["linked"].rows()[0]["unit_ref"]
    linked_wav.unlink()
    gone = dispatch(b, "GET", peaks_url(linked_ref))
    assert gone is not None and gone.status == 410
    assert json.loads(gone.to_bytes())["error"]["code"] == "gone"


def test_peaks_route_http_server_and_snapshot_isolation(tmp_path: Path) -> None:
    wav = _make_tone_bursts_wav(tmp_path / "hearing.wav", rate=8000)
    bucket_dir = tmp_path / "bucket"
    with laceleaf.open(bucket_dir, create=True) as b:
        b.add_files("files", [wav], root=tmp_path, copy=True)
        b.snapshot("v1")
        wav_ref = b["files"].rows()[0]["unit_ref"]

    # Snapshot handle caches outside bucket root.
    with laceleaf.open(bucket_dir, snapshot="v1") as snap:
        snap_resp = dispatch(snap, "GET", peaks_url(wav_ref, bins=20))
        assert snap_resp is not None and snap_resp.status == 200
        assert json.loads(snap_resp.to_bytes())["bins"] == 20
        assert not (bucket_dir / "cache" / "peaks").exists()

    with laceleaf.open(bucket_dir) as b:
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                if not handle_http(self, b):
                    self.send_response(404)
                    self.end_headers()

            def do_HEAD(self) -> None:
                if not handle_http(self, b):
                    self.send_response(404)
                    self.end_headers()

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                pass

        server = HTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=5)
            try:
                conn.request("GET", peaks_url(wav_ref, bins=32))
                r = conn.getresponse()
                assert r.status == 200
                payload = json.loads(r.read())
                assert payload["bins"] == 32 and len(payload["peaks"]) == 32

                conn.request("HEAD", peaks_url(wav_ref, bins=32))
                rh = conn.getresponse()
                assert rh.status == 200 and rh.read() == b""
                assert int(rh.getheader("Content-Length") or "0") > 0
            finally:
                conn.close()
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)


def test_peaks_route_wsgi_and_asgi_adapters(tmp_path: Path, b: laceleaf.Bucket) -> None:
    wav = _make_tone_bursts_wav(tmp_path / "hearing.wav", rate=8000)
    b.add_files("files", [wav], root=tmp_path, copy=True)
    wav_ref = b["files"].rows()[0]["unit_ref"]

    w_app = wsgi_app(b)
    captured: list[str] = []
    w_body = b"".join(
        w_app(
            {"REQUEST_METHOD": "GET", "PATH_INFO": f"/laceleaf/peaks/{wav_ref}", "QUERY_STRING": "bins=16"},
            lambda status, _headers: captured.append(status),
        )
    )
    assert captured[0] == "200 OK"
    assert json.loads(w_body)["bins"] == 16

    a_app = asgi_app(b)

    async def call_asgi() -> tuple[int, bytes]:
        events: list[dict[str, Any]] = []

        async def receive() -> dict[str, Any]:
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(msg: Mapping[str, Any]) -> None:
            events.append(dict(msg))

        await a_app(
            {
                "type": "http",
                "method": "GET",
                "path": f"/laceleaf/peaks/{wav_ref}",
                "raw_path": f"/laceleaf/peaks/{quote(wav_ref, safe='')}".encode(),
                "query_string": b"bins=24",
                "headers": [],
            },
            receive,
            send,
        )
        return int(events[0]["status"]), b"".join(ev["body"] for ev in events[1:])

    a_status, a_body = asyncio.run(call_asgi())
    assert a_status == 200
    assert json.loads(a_body)["bins"] == 24
