"""Regression tests for Iteration 8 AX fixes: transcribe_audio progress logs."""
from __future__ import annotations

import functools
import logging
import os
import selectors
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from conftest import make_pdf, make_wav

import laceleaf
import laceleaf_tools
import laceleaf_tools.media.audio as audio_mod


def test_transcribe_audio_logs_start_progress_and_done(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    clock = [100.0]

    def fake_monotonic() -> float:
        return clock[0]

    class FakeWhisper:
        def __init__(self, model: str, **kwargs: Any) -> None:
            self.model = model

        def transcribe(self, audio_input: Any, **kwargs: Any) -> tuple[Any, None]:
            def gen() -> Any:
                yield SimpleNamespace(start=0.0, end=1.0, text="First segment.")
                clock[0] += 6.0  # past _PROGRESS_LOG_EVERY_S -> triggers mid-file progress line
                yield SimpleNamespace(start=1.0, end=2.0, text="Second segment.")

            return gen(), None

    monkeypatch.setattr(audio_mod.time, "monotonic", fake_monotonic)
    monkeypatch.setattr(audio_mod, "_whisper_model", functools.cache(audio_mod._whisper_model.__wrapped__))
    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=FakeWhisper))

    wav_a = make_wav(tmp_path / "hearing_a.wav", 3.0)
    wav_b = make_wav(tmp_path / "hearing_b.wav", 2.0)
    pdf = make_pdf(tmp_path / "notes.pdf", ["Not audio"])

    with laceleaf.open(tmp_path / "bucket", create=True) as b:
        b.add_files("media", [wav_a, wav_b, pdf], root=tmp_path)
        with caplog.at_level(logging.INFO, logger="laceleaf"):
            res = b["media"].run(laceleaf_tools.transcribe_audio(model="tiny"), into="transcripts", strict=True)
        assert res.summary.with_results == 2
        assert res.summary.nothing_found == 1

    msgs = [r.getMessage() for r in caplog.records if r.name == "laceleaf.audio"]
    assert not any("notes.pdf" in m for m in msgs)
    for name in ("hearing_a.wav", "hearing_b.wav"):
        file_msgs = [m for m in msgs if name in m]
        assert len(file_msgs) == 3, file_msgs
        assert file_msgs[0].startswith(f"transcribe_audio: {name} (") and "faster-whisper (tiny)" in file_msgs[0]
        assert "2.0/" in file_msgs[1] and "(2 segments)" in file_msgs[1]
        assert file_msgs[2].startswith(f"transcribe_audio: {name} done in ") and "(2 segments)" in file_msgs[2]


def test_transcribe_audio_flushes_progress_on_non_tty_stderr(tmp_path: Path) -> None:
    wav = make_wav(tmp_path / "clip.wav", 2.0)
    repo_src = str(Path(__file__).resolve().parents[1] / "src")
    script = f"""
import functools, sys, time
from types import SimpleNamespace
import laceleaf, laceleaf_tools
import laceleaf_tools.media.audio as audio_mod

class SlowWhisper:
    def __init__(self, model, **kwargs):
        pass
    def transcribe(self, audio_input, **kwargs):
        time.sleep(0.45)
        return [SimpleNamespace(start=0.0, end=1.5, text="Spoken line.")], None

audio_mod._whisper_model = functools.cache(audio_mod._whisper_model.__wrapped__)
sys.modules["faster_whisper"] = SimpleNamespace(WhisperModel=SlowWhisper)

with laceleaf.open({str(tmp_path / "bucket")!r}, create=True) as b:
    b.add_files("media", [{str(wav)!r}], root={str(tmp_path)!r})
    b["media"].run(laceleaf_tools.transcribe_audio(model="tiny"), into="transcripts", strict=True)
"""
    env = {**os.environ, "PYTHONPATH": repo_src}
    env.pop("LACELEAF_LOG", None)
    t0 = time.monotonic()
    proc = subprocess.Popen([sys.executable, "-c", script], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout is not None and proc.stderr is not None
    sel = selectors.DefaultSelector()
    sel.register(proc.stderr, selectors.EVENT_READ)
    chunks: list[tuple[float, str]] = []
    try:
        while True:
            events = sel.select(timeout=5.0)
            if not events:
                break
            data = os.read(proc.stderr.fileno(), 4096)
            if not data:
                break
            chunks.append((time.monotonic() - t0, data.decode("utf-8", "replace")))
    finally:
        sel.close()
    stdout_text = proc.stdout.read().decode("utf-8", "replace")
    rc = proc.wait(timeout=10)
    assert rc == 0, chunks
    assert stdout_text == ""

    start_at = next((ts for ts, text in chunks if "transcribe_audio: clip.wav (" in text), None)
    done_at = next((ts for ts, text in chunks if "transcribe_audio: clip.wav done in " in text), None)
    assert start_at is not None and done_at is not None, chunks
    # Start line must flush immediately BEFORE SlowWhisper's 0.45s decode completes.
    assert done_at - start_at >= 0.3, f"expected start flushed before decode finished; chunks={chunks}"

    # LACELEAF_LOG=quiet silences transcribe_audio progress cleanly.
    quiet_proc = subprocess.run(
        [sys.executable, "-c", script.replace(str(tmp_path / "bucket"), str(tmp_path / "bucket_q"))],
        env={**env, "LACELEAF_LOG": "quiet"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert quiet_proc.returncode == 0, quiet_proc.stderr
    assert quiet_proc.stderr == ""

