"""Tests for `hotwords=` support on `laceleaf_tools.transcribe_audio`."""
from __future__ import annotations

import logging
import pydoc
import struct
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import laceleaf
import laceleaf_tools
from laceleaf.core.spec import _resolve_tool_tag, unwrap_tool_fn
from laceleaf.pipeline import recipe_tools
from laceleaf.pipeline.plan import Plan
from laceleaf_tools.media import audio as audio_mod


def _make_wav(path: Path, seconds: float, rate: int = 8000) -> Path:
    frames = round(seconds * rate)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(struct.pack("<h", 0) * frames)
    return path


def _tool_tag(tool: Any) -> str | int | None:
    mt = recipe_tools.made(tool)
    raw = unwrap_tool_fn(mt.fn)
    declared: dict[str, Any] = getattr(raw, "__laceleaf__", {}) or {}
    return _resolve_tool_tag(mt.name, declared.get("tag"), mt.settings)


def test_default_and_none_hotwords_share_identity_and_omit_whisper_kwarg(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    default_tool = laceleaf_tools.transcribe_audio()
    default_ident = recipe_tools.identity(default_tool)
    default_sig = recipe_tools.made(default_tool).settings_sig
    default_tag = _tool_tag(default_tool)

    for equivalent in (
        laceleaf_tools.transcribe_audio(hotwords=None),
        laceleaf_tools.transcribe_audio(hotwords=""),
        laceleaf_tools.transcribe_audio(hotwords="   "),
        laceleaf_tools.transcribe_audio(hotwords=[]),
        laceleaf_tools.transcribe_audio(hotwords=["", "  "]),
    ):
        assert recipe_tools.identity(equivalent) == default_ident
        assert recipe_tools.made(equivalent).settings_sig == default_sig
        assert _tool_tag(equivalent) == default_tag

    seen_kwargs: list[dict[str, Any]] = []

    class _StubWhisper:
        def transcribe(self, _audio: Any, **kwargs: Any) -> tuple[list[Any], None]:
            seen_kwargs.append(dict(kwargs))
            return [SimpleNamespace(start=0.0, end=1.0, text="Opening remarks.")], None

    monkeypatch.setattr(audio_mod, "_get_whisper_model", lambda *_a, **_kw: _StubWhisper())
    wav = _make_wav(tmp_path / "clip.wav", 2.0)

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_files("files", [wav], root=tmp_path)
        res = b.run(laceleaf_tools.transcribe_audio(), over="files", into="tx_default", strict=True)
        assert res.summary.processed == 1
        res_none = b.run(laceleaf_tools.transcribe_audio(hotwords=None), over="files", into="tx_none", strict=True)
        assert res_none.summary.processed == 1

    assert len(seen_kwargs) == 2
    assert all("hotwords" not in kw for kw in seen_kwargs)


def test_hotwords_string_and_sequence_normalize_dedup_and_forward_to_whisper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    list_tool = laceleaf_tools.transcribe_audio(hotwords=["Sarah Hewins", " ", "John Cotter", "Sarah Hewins"])
    tuple_tool = laceleaf_tools.transcribe_audio(hotwords=("Sarah Hewins", "John Cotter"))
    str_tool = laceleaf_tools.transcribe_audio(hotwords="  Sarah Hewins, John Cotter  ")
    plain_str_tool = laceleaf_tools.transcribe_audio(hotwords="  Sarah Hewins John Cotter  ")
    default_tool = laceleaf_tools.transcribe_audio()

    assert recipe_tools.identity(list_tool) == recipe_tools.identity(tuple_tool) == recipe_tools.identity(str_tool)
    assert (
        recipe_tools.made(list_tool).settings_sig
        == recipe_tools.made(tuple_tool).settings_sig
        == recipe_tools.made(str_tool).settings_sig
    )
    assert recipe_tools.identity(list_tool) != recipe_tools.identity(default_tool)
    assert recipe_tools.identity(plain_str_tool) != recipe_tools.identity(default_tool)

    portable_list = recipe_tools.portable(list_tool)
    assert portable_list is not None
    assert portable_list["settings"]["hotwords"] == "Sarah Hewins, John Cotter"
    assert recipe_tools.portable(tuple_tool) == portable_list
    assert recipe_tools.portable(str_tool) == portable_list

    seen_kwargs: list[dict[str, Any]] = []

    class _StubWhisper:
        def transcribe(self, _audio: Any, **kwargs: Any) -> tuple[list[Any], None]:
            seen_kwargs.append(dict(kwargs))
            return [SimpleNamespace(start=0.0, end=1.0, text="Sarah Hewins spoke.")], None

    monkeypatch.setattr(audio_mod, "_get_whisper_model", lambda *_a, **_kw: _StubWhisper())
    wav = _make_wav(tmp_path / "meeting.wav", 2.0)

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_files("files", [wav], root=tmp_path)
        b.run(plain_str_tool, over="files", into="tx_plain", strict=True)
        b.run(list_tool, over="files", into="tx_list", strict=True)

    assert [kw.get("hotwords") for kw in seen_kwargs] == [
        "Sarah Hewins John Cotter",
        "Sarah Hewins, John Cotter",
    ]


@pytest.mark.parametrize(
    "bad_hotwords",
    [123, True, [123], ["Sarah Hewins", None], b"abc", bytearray(b"abc"), memoryview(b"abc"), {"Sarah Hewins"}],
)
def test_hotwords_validation_rejects_invalid_types(bad_hotwords: Any) -> None:
    with pytest.raises(laceleaf.LaceleafError) as exc:
        laceleaf_tools.transcribe_audio(hotwords=bad_hotwords)
    assert exc.value.code == "invalid_argument"


def test_hotwords_token_budget_warns_above_80_and_rejects_above_150(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    seen_calls: list[dict[str, Any]] = []
    seen_encoded: list[tuple[str, bool]] = []

    class _StubTokenizer:
        def encode(self, text: str, *, add_special_tokens: bool = True) -> Any:
            seen_encoded.append((text, add_special_tokens))
            # Count whitespace-separated words as 1 token each for exact boundary testing.
            return SimpleNamespace(ids=list(range(len(text.split()))))

    class _StubWhisper:
        hf_tokenizer = _StubTokenizer()

        def transcribe(self, _audio: Any, **kwargs: Any) -> tuple[list[Any], None]:
            seen_calls.append(dict(kwargs))
            return [SimpleNamespace(start=0.0, end=1.0, text="Budget test.")], None

    monkeypatch.setattr(audio_mod, "_get_whisper_model", lambda *_a, **_kw: _StubWhisper())
    wav = _make_wav(tmp_path / "budget.wav", 2.0)

    ok_words = [f"Term{i}" for i in range(80)]
    warn_words = [f"Term{i}" for i in range(81)]
    max_ok_words = [f"Term{i}" for i in range(150)]
    too_many_words = [f"Term{i}" for i in range(151)]

    with caplog.at_level(logging.WARNING, logger="laceleaf.audio"):
        caplog.clear()
        audio_mod._faster_whisper_transcribe(str(wav), hotwords=", ".join(ok_words))
        assert not [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(seen_calls) == 1
        assert seen_encoded[-1] == (" " + ", ".join(ok_words), False)

        caplog.clear()
        audio_mod._faster_whisper_transcribe(str(wav), hotwords=", ".join(warn_words))
        warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1 and "81 tokens" in warnings[0] and ">80" in warnings[0]
        assert len(seen_calls) == 2

        caplog.clear()
        audio_mod._faster_whisper_transcribe(str(wav), hotwords=", ".join(max_ok_words))
        warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1 and "150 tokens" in warnings[0]
        assert len(seen_calls) == 3

        caplog.clear()
        with pytest.raises(laceleaf.LaceleafError) as exc:
            audio_mod._faster_whisper_transcribe(str(wav), hotwords=", ".join(too_many_words))
        assert exc.value.code == "invalid_argument"
        assert "151 tokens" in str(exc.value) and "limit 150" in str(exc.value)
        assert len(seen_calls) == 3  # transcribe was not called


def test_bucket_cache_invalidation_when_hotwords_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen_kwargs: list[dict[str, Any]] = []

    class _StubWhisper:
        def transcribe(self, _audio: Any, **kwargs: Any) -> tuple[list[Any], None]:
            seen_kwargs.append(dict(kwargs))
            label = kwargs.get("hotwords") or "default"
            return [SimpleNamespace(start=0.0, end=1.0, text=f"Transcript ({label})")], None

    monkeypatch.setattr(audio_mod, "_get_whisper_model", lambda *_a, **_kw: _StubWhisper())
    wav = _make_wav(tmp_path / "hearing.wav", 2.0)

    with laceleaf.open(tmp_path / "b", create=True) as b:
        b.add_files("files", [wav], root=tmp_path)

        r1 = b.run(laceleaf_tools.transcribe_audio(), over="files", into="transcripts", strict=True)
        assert r1.summary.processed == 1
        assert len(seen_kwargs) == 1 and "hotwords" not in seen_kwargs[-1]

        r2 = b.run(laceleaf_tools.transcribe_audio(), over="files", into="transcripts", strict=True)
        assert r2.summary.reused == 1 and r2.summary.processed == 0
        assert len(seen_kwargs) == 1

        r3 = b.run(laceleaf_tools.transcribe_audio(hotwords=None), over="files", into="transcripts", strict=True)
        assert r3.summary.reused == 1 and r3.summary.processed == 0
        assert len(seen_kwargs) == 1

        plan_hw = b["files"].plan(laceleaf_tools.transcribe_audio(hotwords=["Sarah Hewins"]), into="transcripts")
        assert isinstance(plan_hw, Plan)
        assert plan_hw.rerun == {"settings changed": 1} and plan_hw.reused == 0

        r4 = b.run(
            laceleaf_tools.transcribe_audio(hotwords=["Sarah Hewins"]),
            over="files",
            into="transcripts",
            strict=True,
        )
        assert r4.summary.processed == 1
        assert len(seen_kwargs) == 2 and seen_kwargs[-1]["hotwords"] == "Sarah Hewins"
        assert b["transcripts"].rows()[0]["text"] == "Transcript (Sarah Hewins)"

        r5 = b.run(
            laceleaf_tools.transcribe_audio(hotwords="Sarah Hewins"),
            over="files",
            into="transcripts",
            strict=True,
        )
        assert r5.summary.reused == 1 and r5.summary.processed == 0
        assert len(seen_kwargs) == 2

        r6 = b.run(
            laceleaf_tools.transcribe_audio(hotwords=["Sarah Hewins", "John Cotter", "Sarah Hewins"]),
            over="files",
            into="transcripts",
            strict=True,
        )
        assert r6.summary.processed == 1
        assert len(seen_kwargs) == 3 and seen_kwargs[-1]["hotwords"] == "Sarah Hewins, John Cotter"

        r7 = b.run(
            laceleaf_tools.transcribe_audio(hotwords="Sarah Hewins, John Cotter"),
            over="files",
            into="transcripts",
            strict=True,
        )
        assert r7.summary.reused == 1 and r7.summary.processed == 0
        assert len(seen_kwargs) == 3


def test_custom_transcriber_hotwords_forwarding_and_rejection(tmp_path: Path) -> None:
    wav = _make_wav(tmp_path / "sample.wav", 2.0)
    seen: list[dict[str, Any]] = []

    def with_hotwords(path: str, *, hotwords: str | None = None) -> list[dict[str, Any]]:
        seen.append({"path": path, "hotwords": hotwords})
        return [{"t0": 0.0, "t1": 1.0, "text": f"hw={hotwords}"}]

    def without_hotwords(path: str) -> list[dict[str, Any]]:
        return [{"t0": 0.0, "t1": 1.0, "text": "plain"}]

    laceleaf_tools.register_transcriber("test_hw_yes", with_hotwords, version="1")
    laceleaf_tools.register_transcriber("test_hw_no", without_hotwords, version="1")
    try:
        with pytest.raises(laceleaf.LaceleafError) as exc:
            laceleaf_tools.transcribe_audio(engine="test_hw_no", hotwords=["Sarah Hewins"])
        assert exc.value.code == "invalid_argument"
        assert "hotwords" in str(exc.value)

        with laceleaf.open(tmp_path / "b", create=True) as b:
            b.add_files("files", [wav], root=tmp_path)

            b.run(laceleaf_tools.transcribe_audio(engine="test_hw_no", hotwords=None), over="files", into="tx_no", strict=True)
            assert b["tx_no"].rows()[0]["text"] == "plain"

            b.run(
                laceleaf_tools.transcribe_audio(engine="test_hw_yes", hotwords=["Sarah Hewins", "John Cotter"]),
                over="files",
                into="tx_yes",
                strict=True,
            )
            assert seen[-1]["hotwords"] == "Sarah Hewins, John Cotter"
            assert b["tx_yes"].rows()[0]["text"] == "hw=Sarah Hewins, John Cotter"

            b.run(
                laceleaf_tools.transcribe_audio(engine="test_hw_yes"),
                over="files",
                into="tx_yes_none",
                strict=True,
            )
            assert seen[-1]["hotwords"] is None
    finally:
        laceleaf_tools.unregister_transcriber("test_hw_yes")
        laceleaf_tools.unregister_transcriber("test_hw_no")


def test_help_laceleaf_tools_stays_compact_and_documents_hotwords() -> None:
    tools_doc = pydoc.render_doc(laceleaf_tools)
    assert len(tools_doc.splitlines()) < 600

    asr_doc = pydoc.plain(pydoc.render_doc(laceleaf_tools.transcribe_audio))
    assert "hotwords" in asr_doc
    assert "5 to 25" in asr_doc
