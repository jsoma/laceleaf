"""`transcribe_audio(engine="litellm:<model>")` sends the audio to a hosted LiteLLM model, no registration step; the
reply's timed segments become cited rows, and text without usable times becomes one whole-recording row."""
from __future__ import annotations

import base64
import io
import json
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import litellm
import pytest
from conftest import make_wav

import laceleaf
import laceleaf_tools
from laceleaf_tools.media import audio as audio_mod

pytest.importorskip("av")

MODEL = "gemini/gemini-test-audio"
ENGINE = f"litellm:{MODEL}"


@pytest.fixture(autouse=True)
def _forget_litellm_engines():  # type: ignore[no-untyped-def]
    yield
    for name in audio_mod._REGISTRY.names():
        if name.startswith("litellm:"):
            laceleaf_tools.unregister_transcriber(name)


def _reply(content: str, finish_reason: str = "stop", **message: Any) -> dict[str, Any]:
    return {
        "choices": [{"message": {"content": content, **message}, "finish_reason": finish_reason}],
        "usage": {"prompt_tokens": 900, "completion_tokens": 40, "cost": 0.0002},
    }


@pytest.fixture
def replies(monkeypatch: pytest.MonkeyPatch) -> tuple[list[dict[str, Any]], list[str]]:
    """`(calls, queue)`: each `litellm.completion` call is recorded and answered with the next queued content."""
    calls: list[dict[str, Any]] = []
    queue: list[str] = []

    def completion(**kwargs: Any) -> dict[str, Any]:
        calls.append(kwargs)
        return _reply(queue.pop(0) if queue else '{"segments": []}')

    monkeypatch.setattr(litellm, "completion", completion)
    return calls, queue


@pytest.fixture
def audio(b: laceleaf.Bucket, tmp_path: Path) -> laceleaf.Bucket:
    b.add_files("audio", [make_wav(tmp_path / "talk.wav", 10.0)])
    return b


def _segments(*segs: tuple[float, float, str]) -> str:
    return json.dumps({"segments": [{"start": s, "end": e, "text": t} for s, e, t in segs]})


def test_audio_goes_as_an_input_audio_wav_part_and_timed_segments_are_cited(
    audio: laceleaf.Bucket, replies: tuple[list[dict[str, Any]], list[str]],
) -> None:
    b = audio
    calls, queue = replies
    queue.append(_segments((0.5, 2.0, "The council met."), (2.5, 4.0, "It approved the repair.")))
    out = b.run(laceleaf_tools.transcribe_audio(engine=ENGINE, hotwords=["Harbor Board"]), over="audio",
                into="t", strict=True)

    (call,) = calls
    assert call["model"] == MODEL
    (message,) = call["messages"]
    text_part, audio_part = message["content"]
    assert "verbatim" in text_part["text"] and "Harbor Board" in text_part["text"]
    assert audio_part["type"] == "input_audio" and audio_part["input_audio"]["format"] == "wav"
    with wave.open(io.BytesIO(base64.b64decode(audio_part["input_audio"]["data"]))) as w:
        assert (w.getnchannels(), w.getframerate()) == (1, 16000)
        assert abs(w.getnframes() - 10 * 16000) < 400
    assert call["response_format"]["type"] == "json_object" and "response_schema" in call["response_format"]
    assert out.summary.usage[MODEL]["tokens_in"] == 900

    rows = sorted(b["t"].rows(), key=lambda r: r["segment"])
    assert [(r["t0"], r["t1"], r["text"], r["timing"], r["method"]) for r in rows] == [
        (0.5, 2.0, "The council met.", "segments", f"asr:{ENGINE}"),
        (2.5, 4.0, "It approved the repair.", "segments", f"asr:{ENGINE}"),
    ]
    ev = b.read(rows[1]["cite"][0].ref)
    assert (ev.t0, ev.t1) == (2.5, 4.0)


def test_clip_times_are_offset_by_the_clip_start(
    audio: laceleaf.Bucket, replies: tuple[list[dict[str, Any]], list[str]],
) -> None:
    b = audio
    calls, queue = replies
    b.add_table("sections", [{"sid": 1, "file": "talk.wav", "t0": 4.0, "t1": 7.0}], key="sid")
    queue.append(_segments((0.25, 1.0, "said"), (1.5, 3.2, "more")))   # 3.2 overshoots the 3 s clip slightly
    rows = b.run(laceleaf_tools.transcribe_audio(engine=ENGINE), over=b.clips("sections"), into="t", strict=True).rows()
    with wave.open(io.BytesIO(base64.b64decode(calls[0]["messages"][0]["content"][1]["input_audio"]["data"]))) as w:
        assert abs(w.getnframes() - 3 * 16000) < 400
    assert sorted((r["t0"], r["t1"], r["timing"]) for r in rows) == [(4.25, 5.0, "segments"), (5.5, 7.0, "segments")]


@pytest.mark.parametrize(
    "content",
    [
        _segments((0.5, 2.0, "First part."), (3.0, 2.5, "Second part.")),          # end before start
        _segments((0.5, 2.0, "First part."), (3.0, 25.0, "Second part.")),         # past the audio
        _segments((3.0, 4.0, "First part."), (0.5, 2.0, "Second part.")),          # out of order
        json.dumps({"segments": [{"start": 0.5, "end": 2.0, "text": "First part."}, {"text": "Second part."}]}),
        json.dumps({"segments": ["First part.", "Second part."]}),
    ],
)
def test_unusable_times_keep_the_text_as_one_whole_recording_row(
    audio: laceleaf.Bucket, replies: tuple[list[dict[str, Any]], list[str]], content: str,
) -> None:
    b = audio
    replies[1].append(content)
    (row,) = b.run(laceleaf_tools.transcribe_audio(engine=ENGINE), over="audio", into="t", strict=True).rows()
    assert (row["t0"], row["t1"], row["text"], row["timing"]) == (0.0, 10.0, "First part. Second part.", "whole")
    ev = b.read(row["cite"][0].ref)
    assert (ev.t0, ev.t1) == (0.0, 10.0)


def test_whole_recording_row_over_a_clip_spans_the_clip(
    audio: laceleaf.Bucket, replies: tuple[list[dict[str, Any]], list[str]],
) -> None:
    b = audio
    b.add_table("sections", [{"sid": 1, "file": "talk.wav", "t0": 4.0, "t1": 7.0}], key="sid")
    replies[1].append("```\nThe council met.\n```")   # not JSON: fences stripped, text kept
    (row,) = b.run(laceleaf_tools.transcribe_audio(engine=ENGINE), over=b.clips("sections"), into="t", strict=True).rows()
    assert (row["t0"], row["t1"], row["text"], row["timing"]) == (4.0, 7.0, "The council met.", "whole")


def test_empty_transcript_writes_no_rows(audio: laceleaf.Bucket, replies: tuple[list[dict[str, Any]], list[str]]) -> None:
    replies[1].append('{"segments": []}')
    out = audio.run(laceleaf_tools.transcribe_audio(engine=ENGINE), over="audio", into="t", strict=True)
    assert out.rows() == [] and len(replies[0]) == 1


@pytest.mark.parametrize(
    ("reply", "match"),
    [
        (_reply("", refusal="I can't help with that."), "refused the audio"),
        (_reply('{"segments": [', finish_reason="length"), "stopped early"),
        ({"choices": []}, "no completion choices"),
    ],
)
def test_refusal_truncation_and_no_choices_are_invalid_results(
    audio: laceleaf.Bucket, monkeypatch: pytest.MonkeyPatch, reply: dict[str, Any], match: str,
) -> None:
    monkeypatch.setattr(litellm, "completion", lambda **_kw: reply)
    with pytest.raises(laceleaf.LaceleafError, match=match) as exc:
        audio.run(laceleaf_tools.transcribe_audio(engine=ENGINE), over="audio", into="t", strict=True)
    assert exc.value.code == "invalid_result"


def test_provider_failure_is_a_tool_error(audio: laceleaf.Bucket, monkeypatch: pytest.MonkeyPatch) -> None:
    def completion(**_kwargs: Any) -> Any:
        raise litellm.AuthenticationError("bad key", llm_provider="gemini", model=MODEL)

    monkeypatch.setattr(litellm, "completion", completion)
    with pytest.raises(laceleaf.LaceleafError, match="bad key") as exc:
        audio.run(laceleaf_tools.transcribe_audio(engine=ENGINE), over="audio", into="t", strict=True)
    assert exc.value.code == "tool_error"


@pytest.mark.parametrize("engine", ["litellm:nosuchprovider/some-model", "litellm:anthropic/claude-test"])
def test_unknown_or_audio_less_provider_is_a_clear_error_before_any_call(
    replies: tuple[list[dict[str, Any]], list[str]], engine: str,
) -> None:
    with pytest.raises(laceleaf.LaceleafError) as exc:
        laceleaf_tools.transcribe_audio(engine=engine)
    assert exc.value.code == "invalid_argument"
    assert replies[0] == []


def test_plan_counts_litellm_transcription_as_paid_and_local_as_free(audio: laceleaf.Bucket) -> None:
    assert laceleaf_tools.transcribe_audio(engine=ENGINE).paid is True
    assert laceleaf_tools.transcribe_audio().paid is False
    assert audio.plan(laceleaf_tools.transcribe_audio(engine=ENGINE), over="audio", into="hosted").paid_calls == 1
    assert audio.plan(laceleaf_tools.transcribe_audio(), over="audio", into="local").paid_calls == 0


def test_model_name_is_part_of_the_engine_identity(
    audio: laceleaf.Bucket, replies: tuple[list[dict[str, Any]], list[str]],
) -> None:
    other = "litellm:openai/gpt-test-audio"
    tag_a = audio_mod._REGISTRY.version_tag("v", {"engine": ENGINE}, default="faster-whisper")
    tag_b = audio_mod._REGISTRY.version_tag("v", {"engine": other}, default="faster-whisper")
    assert tag_a != tag_b and MODEL in tag_a

    calls = replies[0]
    audio.run(laceleaf_tools.transcribe_audio(engine=ENGINE), over="audio", into="t", strict=True)
    audio.run(laceleaf_tools.transcribe_audio(engine=ENGINE), over="audio", into="t", strict=True)
    assert len(calls) == 1   # same model: the saved result is reused
    audio.run(laceleaf_tools.transcribe_audio(engine=other), over="audio", into="t", strict=True)
    assert [c["model"] for c in calls] == [MODEL, "openai/gpt-test-audio"]


def test_default_engine_stays_local_faster_whisper(
    audio: laceleaf.Bucket, replies: tuple[list[dict[str, Any]], list[str]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[dict[str, Any]] = []

    class _StubWhisper:
        def transcribe(self, _audio: Any, **kwargs: Any) -> tuple[list[Any], None]:
            seen.append(dict(kwargs))
            return [SimpleNamespace(start=0.0, end=1.0, text="local")], None

    monkeypatch.setattr(audio_mod, "_get_whisper_model", lambda *_a, **_kw: _StubWhisper())
    (row,) = audio.run(laceleaf_tools.transcribe_audio(), over="audio", into="t", strict=True).rows()
    assert (row["method"], row["timing"], row["text"]) == ("asr:faster-whisper", "segments", "local")
    assert seen and replies[0] == []


def test_a_start_at_the_clip_end_falls_back_to_the_whole_clip() -> None:
    from laceleaf_tools.media.audio import _decode_timed_segments

    reply = '{"segments": [{"start": 0, "end": 1.9, "text": "here"}, {"start": 2.0, "end": 2.2, "text": "now"}]}'
    assert _decode_timed_segments(reply, 2.0, "t") == [{"t0": 0.0, "t1": 2.0, "text": "here now", "timing": "whole"}]
