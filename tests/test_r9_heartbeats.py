"""Unit and subprocess tests for Round 9 periodic progress heartbeats (laceleaf.log, audio, extract)."""
from __future__ import annotations

import functools
import importlib
import logging
import os
import selectors
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from conftest import make_pdf, make_wav
from pydantic import BaseModel

import laceleaf
import laceleaf_tools
import laceleaf_tools.media.audio as audio_mod
from laceleaf.log import get_logger, heartbeat

extract_mod = importlib.import_module("laceleaf_tools.extraction.extract")


def _heartbeat_threads() -> list[threading.Thread]:
    return [t for t in threading.enumerate() if t.name == "laceleaf-heartbeat" and t.is_alive()]


def test_heartbeat_emits_and_stops_cleanly_on_exit_and_exception(caplog: pytest.LogCaptureFixture) -> None:
    log = get_logger("laceleaf.test_hb_basic")
    with caplog.at_level(logging.INFO, logger="laceleaf"):
        with heartbeat(log, lambda elapsed: f"hb-fn ({elapsed:.2f}s)", interval_s=0.05):
            time.sleep(0.18)
        count_after_exit = len([r for r in caplog.records if r.name == "laceleaf.test_hb_basic"])
        assert count_after_exit >= 2, [r.getMessage() for r in caplog.records]
        assert not _heartbeat_threads()
        time.sleep(0.10)
        assert len([r for r in caplog.records if r.name == "laceleaf.test_hb_basic"]) == count_after_exit

    # Also verify %-format string and clean shutdown when the body raises.
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="laceleaf"):
        with pytest.raises(RuntimeError, match="boom"), heartbeat(log, "hb-fmt (%.0f s)", interval_s=0.05):
            time.sleep(0.12)
            raise RuntimeError("boom")
        assert not _heartbeat_threads()
        msgs = [r.getMessage() for r in caplog.records if r.name == "laceleaf.test_hb_basic"]
        assert any(m.startswith("hb-fmt (") for m in msgs), msgs
        count_after_err = len(msgs)
        time.sleep(0.10)
        assert len([r for r in caplog.records if r.name == "laceleaf.test_hb_basic"]) == count_after_err


def test_heartbeat_touch_suppresses_when_active(caplog: pytest.LogCaptureFixture) -> None:
    log = get_logger("laceleaf.test_hb_touch")
    with caplog.at_level(logging.INFO, logger="laceleaf"):
        with heartbeat(log, "still waiting (%.0f s)", interval_s=0.08) as hb:
            for _ in range(6):
                time.sleep(0.03)
                hb.touch()
            active_msgs = [r.getMessage() for r in caplog.records if r.name == "laceleaf.test_hb_touch"]
            assert active_msgs == [], f"expected touch() to suppress heartbeat, got {active_msgs}"
            time.sleep(0.14)
        silent_msgs = [r.getMessage() for r in caplog.records if r.name == "laceleaf.test_hb_touch"]
        assert len(silent_msgs) >= 1, "expected heartbeat once activity stops"
    assert not _heartbeat_threads()


def test_heartbeat_respects_disabled_logger_and_quiet_env(caplog: pytest.LogCaptureFixture) -> None:
    log = get_logger("laceleaf.test_hb_disabled")
    prev_level = log.level
    log.setLevel(logging.WARNING)
    try:
        with (
            caplog.at_level(logging.INFO, logger="laceleaf"),
            heartbeat(log, "should not fire (%.0f s)", interval_s=0.04),
        ):
            assert not _heartbeat_threads(), "disabled logger must not start a heartbeat thread"
            time.sleep(0.10)
        assert [r for r in caplog.records if r.name == "laceleaf.test_hb_disabled"] == []
    finally:
        log.setLevel(prev_level)

    # In a clean subprocess with LACELEAF_LOG=quiet, zero heartbeat threads are created and stderr is empty.
    repo_src = str(Path(__file__).resolve().parents[1] / "src")
    script = """
import threading, time
from laceleaf.log import get_logger, heartbeat

log = get_logger("laceleaf.test_hb_quiet")
with heartbeat(log, "quiet (%.0f s)", interval_s=0.04):
    hb_threads = [t for t in threading.enumerate() if t.name == "laceleaf-heartbeat" and t.is_alive()]
    assert not hb_threads, f"unexpected heartbeat threads: {hb_threads}"
    time.sleep(0.10)
"""
    env = {**os.environ, "PYTHONPATH": repo_src, "LACELEAF_LOG": "quiet"}
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert proc.stderr == ""


def test_transcribe_audio_emits_heartbeat_during_silent_pre_segment_gap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    class SlowStartWhisper:
        def __init__(self, model: str, **kwargs: Any) -> None:
            self.model = model

        def transcribe(self, audio_input: Any, **kwargs: Any) -> tuple[Any, None]:
            def gen() -> Any:
                time.sleep(0.25)
                yield SimpleNamespace(start=0.0, end=1.2, text="First spoken sentence.")

            return gen(), None

    monkeypatch.setattr(audio_mod, "_PROGRESS_LOG_EVERY_S", 0.08)
    monkeypatch.setattr(audio_mod, "_whisper_model", functools.cache(audio_mod._whisper_model.__wrapped__))
    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=SlowStartWhisper))

    wav = make_wav(tmp_path / "hearing.wav", 2.0)
    with laceleaf.open(tmp_path / "bucket", create=True) as b:
        b.add_files("media", [wav], root=tmp_path)
        with caplog.at_level(logging.INFO, logger="laceleaf"):
            res = b["media"].run(laceleaf_tools.transcribe_audio(model="tiny"), into="transcripts", strict=True)
        assert res.summary.with_results == 1

    assert not _heartbeat_threads()
    msgs = [r.getMessage() for r in caplog.records if r.name == "laceleaf.audio"]
    assert len(msgs) >= 3, msgs
    assert msgs[0].startswith("transcribe_audio: hearing.wav (") and "faster-whisper (tiny)" in msgs[0]
    hb_msgs = [m for m in msgs[1:-1] if "still running" in m and "keep it running" in m]
    assert len(hb_msgs) >= 2, msgs
    assert msgs[-1].startswith("transcribe_audio: hearing.wav done in ") and "(1 segment)" in msgs[-1]


def test_transcribe_audio_heartbeat_flushes_on_non_tty_stderr(tmp_path: Path) -> None:
    wav = make_wav(tmp_path / "clip.wav", 2.0)
    repo_src = str(Path(__file__).resolve().parents[1] / "src")
    script = f"""
import functools, sys, time
from types import SimpleNamespace
import laceleaf, laceleaf_tools
import laceleaf_tools.media.audio as audio_mod

audio_mod._PROGRESS_LOG_EVERY_S = 0.08

class SlowWhisper:
    def __init__(self, model, **kwargs):
        pass
    def transcribe(self, audio_input, **kwargs):
        def gen():
            time.sleep(0.26)
            yield SimpleNamespace(start=0.0, end=1.5, text="Spoken line.")
        return gen(), None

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
    hb_at = next((ts for ts, text in chunks if "transcribe_audio: clip.wav still running (" in text), None)
    done_at = next((ts for ts, text in chunks if "transcribe_audio: clip.wav done in " in text), None)
    assert start_at is not None and hb_at is not None and done_at is not None, chunks
    assert start_at <= hb_at < done_at, chunks
    assert done_at - hb_at >= 0.05, f"expected heartbeat flushed before transcription finished; chunks={chunks}"


def test_transcribe_audio_no_double_log_while_segments_stream(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class StreamingWhisper:
        def __init__(self, model: str, **kwargs: Any) -> None:
            self.model = model

        def transcribe(self, audio_input: Any, **kwargs: Any) -> tuple[Any, None]:
            def gen() -> Any:
                for i in range(8):
                    time.sleep(0.03)
                    yield SimpleNamespace(start=float(i) * 0.2, end=float(i + 1) * 0.2, text=f"Segment {i}.")

            return gen(), None

    timestamps: list[tuple[float, str]] = []

    class _RecordingHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            if record.name == "laceleaf.audio":
                timestamps.append((time.monotonic(), record.getMessage()))

    handler = _RecordingHandler()
    audio_log = logging.getLogger("laceleaf.audio")
    audio_log.addHandler(handler)
    monkeypatch.setattr(audio_mod, "_PROGRESS_LOG_EVERY_S", 0.08)
    monkeypatch.setattr(audio_mod, "_whisper_model", functools.cache(audio_mod._whisper_model.__wrapped__))
    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=StreamingWhisper))

    wav = make_wav(tmp_path / "stream.wav", 2.0)
    try:
        with laceleaf.open(tmp_path / "bucket", create=True) as b:
            b.add_files("media", [wav], root=tmp_path)
            b["media"].run(laceleaf_tools.transcribe_audio(model="tiny"), into="transcripts", strict=True)
    finally:
        audio_log.removeHandler(handler)

    mid = [
        (ts, msg)
        for ts, msg in timestamps
        if not msg.startswith("transcribe_audio: stream.wav (") and not msg.startswith("transcribe_audio: stream.wav done in ")
    ]
    assert len(mid) >= 2, timestamps
    for (t_prev, m_prev), (t_curr, m_curr) in zip(mid, mid[1:], strict=False):
        assert t_curr - t_prev >= 0.06, f"double-logged progress lines too close: {(t_prev, m_prev)} vs {(t_curr, m_curr)}"


class _Award(BaseModel):
    vendor: str | None = None


def test_extract_heartbeat_on_slow_call_and_quiet_when_fast(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    delay_box = [0.0]

    def fake_extractor(system_prompt: str, user_content: Any, *, model: str | None = None) -> dict[str, Any]:
        if delay_box[0] > 0.0:
            time.sleep(delay_box[0])
        return {"found": [{"field": "vendor", "value": "Acme Corp", "quote": "Acme Corp"}]}

    engine_name = "r9_test_slow_extractor"
    laceleaf_tools.register_extractor(engine_name, fake_extractor, version="1")
    monkeypatch.setattr(extract_mod, "_HEARTBEAT_EVERY_S", 0.08)

    try:
        pdf = make_pdf(tmp_path / "report.pdf", ["Vendor Acme Corp approved."])
        with laceleaf.open(tmp_path / "bucket", create=True) as b:
            b.add_files("docs", [pdf], root=tmp_path)

            # Fast (<interval) call emits zero extract logs.
            delay_box[0] = 0.0
            with caplog.at_level(logging.INFO, logger="laceleaf"):
                b.run(
                    laceleaf_tools.extract(schema=_Award, engine=engine_name, model="fake/fast-model"),
                    over=b.pages("docs"),
                    into="fast_out",
                    strict=True,
                )
            assert [r for r in caplog.records if r.name == "laceleaf.extract"] == []
            assert not _heartbeat_threads()

            # Slow (>=interval) call emits periodic heartbeat lines with label and model.
            caplog.clear()
            delay_box[0] = 0.22
            with caplog.at_level(logging.INFO, logger="laceleaf"):
                b.run(
                    laceleaf_tools.extract(schema=_Award, engine=engine_name, model="fake/slow-model"),
                    over=b.pages("docs"),
                    into="slow_out",
                    strict=True,
                )
            msgs = [r.getMessage() for r in caplog.records if r.name == "laceleaf.extract"]
            assert len(msgs) >= 2, msgs
            assert all(
                "extract: report.pdf p.1 waiting on fake/slow-model (" in m and "keep it running" in m
                for m in msgs
            ), msgs
            assert not _heartbeat_threads()

            # Selection with group_by uses the group label.
            caplog.clear()
            b.add_table("notes", [{"file": "group_doc.pdf", "text": "Vendor Acme Corp"}], key="file")
            with caplog.at_level(logging.INFO, logger="laceleaf"):
                b.run(
                    laceleaf_tools.extract(
                        schema=_Award, engine=engine_name, model="fake/slow-model", source="text", input="selection"
                    ),
                    over=b["notes"],
                    group_by="file",
                    into="group_out",
                    strict=True,
                )
            group_msgs = [r.getMessage() for r in caplog.records if r.name == "laceleaf.extract"]
            assert len(group_msgs) >= 2, group_msgs
            assert all("extract: group_doc.pdf waiting on fake/slow-model (" in m for m in group_msgs), group_msgs
            assert not _heartbeat_threads()
    finally:
        laceleaf_tools.unregister_extractor(engine_name)


def test_extract_heartbeat_flushes_stderr_and_respects_laceleaf_log_quiet(tmp_path: Path) -> None:
    pdf = make_pdf(tmp_path / "doc.pdf", ["Vendor Acme Corp approved."])
    repo_src = str(Path(__file__).resolve().parents[1] / "src")
    script = f"""
import importlib, os, threading, time
from pydantic import BaseModel
import laceleaf, laceleaf_tools

extract_mod = importlib.import_module("laceleaf_tools.extraction.extract")
extract_mod._HEARTBEAT_EVERY_S = 0.08

class Award(BaseModel):
    vendor: str | None = None

def slow_extractor(system_prompt, user_content, *, model=None):
    if os.environ.get("LACELEAF_LOG") == "quiet":
        hb = [t for t in threading.enumerate() if t.name == "laceleaf-heartbeat" and t.is_alive()]
        assert not hb, f"unexpected heartbeat threads under LACELEAF_LOG=quiet: {{hb}}"
    time.sleep(0.22)
    return {{"found": [{{"field": "vendor", "value": "Acme Corp", "quote": "Acme Corp"}}]}}

laceleaf_tools.register_extractor("subproc_slow", slow_extractor, version="1")
with laceleaf.open({str(tmp_path / "bucket")!r}, create=True) as b:
    b.add_files("docs", [{str(pdf)!r}], root={str(tmp_path)!r})
    b.run(
        laceleaf_tools.extract(schema=Award, engine="subproc_slow", model="gemini/slow-test"),
        over=b.pages("docs"),
        into="facts",
        strict=True,
    )
"""
    env = {**os.environ, "PYTHONPATH": repo_src}
    env.pop("LACELEAF_LOG", None)
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == ""
    lines = [ln for ln in proc.stderr.splitlines() if "extract:" in ln]
    assert len(lines) >= 2, proc.stderr
    assert all("extract: doc.pdf p.1 waiting on gemini/slow-test (" in ln and "keep it running" in ln for ln in lines), lines

    quiet_proc = subprocess.run(
        [sys.executable, "-c", script.replace(str(tmp_path / "bucket"), str(tmp_path / "bucket_q"))],
        env={**env, "LACELEAF_LOG": "quiet"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert quiet_proc.returncode == 0, quiet_proc.stderr
    assert quiet_proc.stderr == ""
