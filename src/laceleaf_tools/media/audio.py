"""Bundled audio/video transcription tool with TimeRange citations.

Install with `python -m pip install 'laceleaf[audio]'` (PyAV and faster-whisper).
Model weights are downloaded on first run unless already cached locally.
"""
from __future__ import annotations

import base64
import contextlib
import contextvars
import functools
import io
import json
import math
import re
import shutil
import tempfile
import threading
import time
import wave
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

import laceleaf
from laceleaf import ConfiguredTool
from laceleaf import offline as offline_mod
from laceleaf.errors import import_optional
from laceleaf.log import Heartbeat, get_logger, heartbeat
from laceleaf.media.formats import open_av_stream

from .._common._llm import completion_text, model_max_tokens, request
from .._common._registry import EngineEntry, EngineRef, EngineRegistry, wrap_bound_tool

_log = get_logger("laceleaf.audio")
_CURRENT_FILE: contextvars.ContextVar[str | None] = contextvars.ContextVar("_laceleaf_audio_file", default=None)
_CURRENT_HEARTBEAT: contextvars.ContextVar[Heartbeat | None] = contextvars.ContextVar(
    "_laceleaf_audio_heartbeat", default=None
)
_PROGRESS_LOG_EVERY_S: float = 5.0


def _segments(n: int) -> str:
    return "1 segment" if n == 1 else f"{n} segments"

_ASR_TOOL_VERSION: str = "2"
DEFAULT_WHISPER_MODEL: str = "large-v3-turbo"
_HOTWORDS_WARN_TOKENS: int = 80
_HOTWORDS_MAX_TOKENS: int = 150
_INSTALL_AUDIO_HINT: str = (
    "The 'faster-whisper' transcriber needs faster-whisper and PyAV. "
    "Install them with python -m pip install 'laceleaf[audio]'. "
    "The first run downloads Whisper weights unless they are cached."
)


@dataclass(frozen=True, slots=True)
class TranscriberRef(EngineRef):
    """Fingerprintable transcriber identity bound into tool settings so engine updates participate in Laceleaf recipes."""

    # CPU threads tune execution without changing the saved recipe.
    cpu_threads: int | None = None

    def __laceleaf_portable_kwargs__(self) -> dict[str, Any] | None:
        out: dict[str, Any] = {"engine": self.name}
        if self.cpu_threads is not None:
            out["cpu_threads"] = self.cpu_threads
        return out


LITELLM_ENGINE_PREFIX = "litellm:"


def _transcriber_is_hosted(engine: Any) -> bool:
    """Whether a `transcribe_audio` engine setting (a name or a `TranscriberRef`) calls a hosted model per unit."""
    name = engine.name if isinstance(engine, EngineRef) else engine
    return isinstance(name, str) and name.startswith(LITELLM_ENGINE_PREFIX)


class _TranscriberRegistry(EngineRegistry[TranscriberRef]):
    """The transcriber registry, which also resolves `"litellm:<model>"` names to a hosted audio-model engine on
    first use."""

    __slots__ = ()

    def get(self, engine: str | TranscriberRef) -> EngineEntry:
        name = engine.name if isinstance(engine, TranscriberRef) else engine
        if isinstance(name, str) and name.startswith(LITELLM_ENGINE_PREFIX) and self.lookup(name) is None:
            self.register(name, _litellm_transcriber(name.removeprefix(LITELLM_ENGINE_PREFIX)), version="1")
        return super().get(engine)


_REGISTRY: _TranscriberRegistry = _TranscriberRegistry(
    label="transcriber",
    allowed_options=frozenset({"model", "language", "hotwords", "cpu_threads"}),
    ref_type=TranscriberRef,
)
_MODELS_LOCK = threading.Lock()


_WHISPER_REQUIRED_FILES: tuple[str, ...] = ("config.json", "model.bin", "tokenizer.json")
_WHISPER_VOCAB_FILES: tuple[str, ...] = ("vocabulary.json", "vocabulary.txt")


def whisper_missing_files(path: Path) -> list[str]:
    """Return required Whisper plain files missing from `path` (catches empty/broken HF snapshots)."""
    missing = [name for name in _WHISPER_REQUIRED_FILES if not (path / name).is_file()]
    if not any((path / name).is_file() for name in _WHISPER_VOCAB_FILES):
        missing.append("vocabulary.json|vocabulary.txt")
    return missing


def _validate_local_whisper_dir(path: Path, source: str) -> Path:
    missing = whisper_missing_files(path)
    if missing:
        raise laceleaf.LaceleafError(
            "invalid_argument",
            f"{source} ({path}) is missing required Whisper file(s): {', '.join(missing)}",
        )
    return path


def _resolve_local_whisper_model(model: str) -> tuple[str, bool]:
    """Return `(model_or_local_dir, local_files_only)` preferring direct paths, staged dirs, and local cache."""
    if Path(model).is_dir():
        return str(_validate_local_whisper_dir(Path(model), f"Whisper model directory {model!r}")), True
    override = offline_mod.model_dir("whisper", model)
    flat = offline_mod.model_dir("whisper")
    if override is not None and flat is not None and override == flat and not (flat / "model.bin").is_file():
        override = None
    if override is not None:
        return str(_validate_local_whisper_dir(override, "Whisper model directory")), True
    offline_mod.prepare_offline_import_env()
    fw = import_optional("faster_whisper", _INSTALL_AUDIO_HINT)
    download_fn = getattr(fw, "download_model", None)
    if callable(download_fn):
        try:
            cached = Path(download_fn(model, local_files_only=True))
            if not whisper_missing_files(cached):
                return str(cached), True
        except Exception:
            pass
    if offline_mod.is_offline():
        raise laceleaf.LaceleafError(
            "offline",
            f"Whisper model {model!r} is not cached locally (with tokenizer.json); "
            f"run `laceleaf models prefetch <dir> whisper:{model}` and pass models_dir= or set LACELEAF_MODELS_DIR",
        )
    return model, False


def _prefetch_whisper(dest_dir: Path, variant: str | None) -> None:
    model = variant or DEFAULT_WHISPER_MODEL
    target_dir = offline_mod._safe_subpath(dest_dir, model)
    fw = import_optional(
        "faster_whisper",
        "Prefetching Whisper models needs faster-whisper. Install it with python -m pip install 'laceleaf[audio]'.",
    )
    src_dir = Path(fw.download_model(model))
    missing = whisper_missing_files(src_dir)
    if missing:
        raise laceleaf.LaceleafError(
            "corrupt_blob",
            f"downloaded Whisper snapshot for {model!r} at {src_dir} is incomplete (missing {', '.join(missing)})",
        )
    target_dir.mkdir(parents=True, exist_ok=True)
    for child in sorted(src_dir.iterdir()):
        if child.is_file():
            dest_file = target_dir / child.name
            if child.resolve() != dest_file.resolve():
                shutil.copy2(child, dest_file)


laceleaf.register_model("whisper", _prefetch_whisper, default_variant=DEFAULT_WHISPER_MODEL)


def decode_audio_16k_mono(path: str, t0: float | None = None, t1: float | None = None) -> Any:
    """Decode local audio/video via `open_av_stream` (`protocol_whitelist=""`) to 16 kHz mono float32 PCM: all of
    it, or `[t0, t1)` seconds from its start (either end may be left open), seeking to `t0` instead of decoding
    from 0."""
    av = import_optional("av", _INSTALL_AUDIO_HINT)
    resampler = av.audio.resampler.AudioResampler(format="fltp", layout="mono", rate=16000)
    chunks: list[Any] = []
    start: float | None = None
    got = 0
    with open_av_stream(path) as container:
        audio_streams = [s for s in container.streams if s.type == "audio"]
        if not audio_streams:
            return np.zeros(0, dtype=np.float32)
        base = (container.start_time or 0) / 1_000_000   # frame times count from the container's start time
        if t0 is not None and t0 > 0:
            with contextlib.suppress(av.error.FFmpegError):
                container.seek(int((t0 + base) * 1_000_000), backward=True, any_frame=False)
        for frame in container.decode(audio_streams[0]):
            if start is None:
                start = float(frame.time) - base if frame.time is not None else 0.0
            for resampled in resampler.resample(frame):
                arr = resampled.to_ndarray()
                chunks.append(arr[0] if arr.ndim > 1 else arr)
                got += len(chunks[-1])
            if t1 is not None and start + got / 16000.0 >= t1:
                break
        for resampled in resampler.resample(None):
            arr = resampled.to_ndarray()
            chunks.append(arr[0] if arr.ndim > 1 else arr)
    if not chunks or start is None:
        return np.zeros(0, dtype=np.float32)
    audio = np.concatenate(chunks)
    if t0 is not None or t1 is not None:
        lo = max(0, round(((t0 or 0.0) - start) * 16000))
        audio = audio[lo:None if t1 is None else max(0, round((t1 - start) * 16000))]
    return np.ascontiguousarray(audio, dtype=np.float32)


def write_wav_16k(path: Path | BinaryIO, audio: Any) -> None:
    pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path) if isinstance(path, Path) else path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(pcm.tobytes())


@functools.lru_cache(maxsize=2)
def _whisper_model(
    model: str,
    device: str,
    compute_type: str,
    cpu_threads: int,
    local_files_only: bool = False,
) -> Any:
    WhisperModel = import_optional("faster_whisper", _INSTALL_AUDIO_HINT).WhisperModel
    if local_files_only:
        return WhisperModel(model, device=device, compute_type=compute_type, cpu_threads=cpu_threads, local_files_only=True)
    return WhisperModel(model, device=device, compute_type=compute_type, cpu_threads=cpu_threads)


def _get_whisper_model(model: str, *, device: str = "cpu", compute_type: str = "int8", cpu_threads: int = 0) -> Any:
    with _MODELS_LOCK:   # one model per setting: building one downloads and loads its weights
        resolved_model, local_only = _resolve_local_whisper_model(model)
        if local_only:
            return _whisper_model(resolved_model, device, compute_type, cpu_threads, True)
        return _whisper_model(resolved_model, device, compute_type, cpu_threads)


def _faster_whisper_transcribe(
    path: str | np.ndarray,
    *,
    model: str = DEFAULT_WHISPER_MODEL,
    language: str | None = None,
    hotwords: str | None = None,
    cpu_threads: int = 0,
) -> list[dict[str, Any]]:
    whisper = _get_whisper_model(model, cpu_threads=cpu_threads)
    if not isinstance(path, np.ndarray) and not Path(path).is_file():
        raise laceleaf.LaceleafError("not_found", f"audio file does not exist: {path!r}")
    kwargs: dict[str, Any] = {"vad_filter": True}
    if language is not None:
        kwargs["language"] = language
    if hotwords is not None:
        hf_tokenizer = getattr(whisper, "hf_tokenizer", None)
        if hf_tokenizer is not None:
            n_tok = len(hf_tokenizer.encode(" " + hotwords, add_special_tokens=False).ids)
            if n_tok > _HOTWORDS_MAX_TOKENS:
                raise laceleaf.LaceleafError(
                    "invalid_argument",
                    f"hotwords is too long ({n_tok} tokens, limit {_HOTWORDS_MAX_TOKENS}). "
                    "Keep to 5 to 25 names or terms.",
                )
            if n_tok > _HOTWORDS_WARN_TOKENS:
                _log.warning(
                    "transcribe_audio: hotwords is %d tokens (>%d reduces 30s decoding headroom and "
                    "increases hallucinations; prefer 10-25 rare names/terms)",
                    n_tok,
                    _HOTWORDS_WARN_TOKENS,
                )
        kwargs["hotwords"] = hotwords
    audio_input = path if isinstance(path, np.ndarray) else decode_audio_16k_mono(path)
    raw_segments, _info = whisper.transcribe(audio_input, **kwargs)
    total_s = len(audio_input) / 16000.0 if hasattr(audio_input, "__len__") and len(audio_input) else 0.0
    label = _CURRENT_FILE.get() or ("clip" if isinstance(path, np.ndarray) else Path(path).name)
    hb = _CURRENT_HEARTBEAT.get()
    last_log = time.monotonic()
    out: list[dict[str, Any]] = []
    for seg in raw_segments:
        text = str(getattr(seg, "text", "")).strip()
        if not text:
            continue
        t0 = round(max(0.0, float(seg.start)), 3)
        t1 = round(float(seg.end), 3)
        if t1 > t0:
            out.append({"t0": t0, "t1": t1, "text": text})
        now = time.monotonic()
        if hb.claim(_PROGRESS_LOG_EVERY_S, now) if hb is not None else now - last_log >= _PROGRESS_LOG_EVERY_S:
            last_log = now
            if total_s > 0.0:
                _log.info("transcribe_audio: %s %.1f/%.1f s (%s)", label, min(t1, total_s), total_s, _segments(len(out)))
            else:
                _log.info("transcribe_audio: %s %.1f s (%s)", label, t1, _segments(len(out)))
    return out


def register_transcriber(name: str, fn: Callable[..., Any], *, version: str | int = "1") -> None:
    """Register a named transcriber returning a list of `{'t0': float, 't1': float, 'text': str}` segments.
    Over a Clip, `fn` gets the clip as a 16 kHz mono WAV path (or, if `fn.accepts_audio` is true, its float32
    samples); its times count from the clip's start. A segment may add `'timing': 'whole'` when its text has no
    usable times: it is then cited to the whole file or clip."""
    _REGISTRY.register(name, fn, version=version)


def unregister_transcriber(name: str) -> None:
    """Remove a previously registered transcriber by name."""
    _REGISTRY.unregister(name)


def _normalize_hotwords(hotwords: str | Sequence[str] | None) -> str | None:
    if hotwords is None:
        return None
    if isinstance(hotwords, str):
        return hotwords.strip() or None
    if isinstance(hotwords, Sequence) and not isinstance(hotwords, (bytes, bytearray, memoryview)):
        parts: list[str] = []
        for item in hotwords:
            if not isinstance(item, str):
                raise laceleaf.LaceleafError("invalid_argument", f"hotwords items must be strings, not {item!r}")
            cleaned = item.strip()
            if cleaned:
                parts.append(cleaned)
        return ", ".join(dict.fromkeys(parts)) if parts else None
    raise laceleaf.LaceleafError(
        "invalid_argument",
        f"hotwords must be a string, a sequence of strings, or None, not {hotwords!r}",
    )


def _check_transcriber_options(
    entry: EngineEntry,
    model: str | None,
    language: str | None,
    hotwords: str | Sequence[str] | None,
    cpu_threads: int | None,
) -> str | None:
    for key, value in (("model", model), ("language", language)):
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise laceleaf.LaceleafError("invalid_argument", f"{key} must be a non-empty string or None, not {value!r}")
    normalized_hotwords = _normalize_hotwords(hotwords)
    if cpu_threads is not None and (type(cpu_threads) is not int or cpu_threads < 0):
        raise laceleaf.LaceleafError("invalid_argument", "cpu_threads must be a nonnegative integer")
    for key, option in (
        ("model", model),
        ("language", language),
        ("hotwords", normalized_hotwords),
        ("cpu_threads", cpu_threads),
    ):
        if option is not None and key not in entry.options:
            raise laceleaf.LaceleafError("invalid_argument", f"transcriber {entry.name!r} does not accept {key}={option!r}")
    return normalized_hotwords


_faster_whisper_transcribe.accepts_audio = True  # type: ignore[attr-defined]
register_transcriber("faster-whisper", _faster_whisper_transcribe, version="3")


_LITELLM_ASR_PROMPT = (
    "Transcribe the speech in this audio verbatim, in the order it is spoken. Split it into segments of a sentence "
    "or a short phrase and give each its start and end time in seconds from the start of the audio, which is "
    "{duration:.2f} seconds long.{extra} "
    'Reply with JSON only: {{"segments": [{{"start": ..., "end": ..., "text": ...}}, ...]}}, with an empty segments '
    "list when there is no speech. No commentary, no speaker labels, no sound descriptions, no markdown."
)
_OUTER_FENCE = re.compile(r"```[^\n]*\n(.*?)\n?```", re.DOTALL)
_SEGMENT_END_SLACK_S: float = 0.5   # a model's last end time may overshoot the audio slightly; it is clamped


def _timed_segments_schema(*, closed: bool) -> dict[str, Any]:
    """`{"segments": [{"start", "end", "text"}]}`; `closed` adds `additionalProperties: false`, which OpenAI- and
    Anthropic-style structured output want and Gemini's response schema does not take."""
    item: dict[str, Any] = {
        "type": "object",
        "properties": {"start": {"type": "number"}, "end": {"type": "number"}, "text": {"type": "string"}},
        "required": ["start", "end", "text"],
    }
    schema: dict[str, Any] = {
        "type": "object", "properties": {"segments": {"type": "array", "items": item}}, "required": ["segments"],
    }
    if closed:
        item["additionalProperties"] = False
        schema["additionalProperties"] = False
    return schema


def _timed_segments_response_format(litellm: Any, model: str) -> dict[str, Any] | None:
    """Gemini (native or Vertex) takes LiteLLM's `json_object` + `response_schema`; other models that LiteLLM says
    support a response schema get the generic `json_schema` form; the rest rely on the JSON the prompt asks for."""
    if model.strip().lower().split("/", 1)[0] in ("gemini", "vertex_ai"):
        return {"type": "json_object", "response_schema": _timed_segments_schema(closed=False)}
    try:
        supported = bool(litellm.supports_response_schema(model))
    except Exception:
        supported = False
    if not supported:
        return None
    return {"type": "json_schema", "json_schema": {"name": "transcript", "schema": _timed_segments_schema(closed=True)}}


def _segment_span(start: Any, end: Any, duration: float) -> tuple[float, float] | None:
    if isinstance(start, bool) or isinstance(end, bool) or not isinstance(start, (int, float)) or not isinstance(
        end, (int, float)
    ):
        return None
    t0, t1 = float(start), float(end)
    if not (math.isfinite(t0) and math.isfinite(t1) and 0.0 <= t0 < t1 <= duration + _SEGMENT_END_SLACK_S):
        return None
    t1 = min(t1, duration)
    return (t0, t1) if t0 < t1 else None   # a start at or past the end leaves no span once clamped


def _reply_segments(text: str, label: str) -> list[Any] | None:
    """The segment list of a JSON reply (a bare `{"text"}` object counts as one untimed segment); None when the
    reply is not JSON."""
    try:
        data = json.loads(text)
    except ValueError:
        return None
    raw = data.get("segments") if isinstance(data, dict) else data
    if isinstance(raw, list):
        return raw
    if isinstance(data, dict) and isinstance(data.get("text"), str):
        return [data["text"]]
    raise laceleaf.LaceleafError("invalid_result", f"transcriber {label!r} returned JSON without segments: {text!r:.120}")


def _decode_timed_segments(content: str, duration: float, label: str) -> list[dict[str, Any]]:
    """A model reply as transcriber segments: timed segments when every one has a usable, in-order time range;
    otherwise (or when the reply is plain text rather than the JSON asked for) one `'timing': 'whole'` segment
    with all of the text over the whole audio. No text means no segments."""
    stripped = content.strip()
    fenced = _OUTER_FENCE.fullmatch(stripped)
    text = fenced.group(1).strip() if fenced else stripped
    if not text:
        return []
    raw = _reply_segments(text, label)
    if raw is None:
        return [{"t0": 0.0, "t1": duration, "text": text, "timing": "whole"}]
    texts: list[str] = []
    timed: list[dict[str, Any]] = []
    in_order = True
    for index, item in enumerate(raw):
        if isinstance(item, str):
            if item.strip():
                texts.append(item.strip())
                in_order = False
            continue
        if not isinstance(item, dict) or not isinstance(item.get("text"), str):
            raise laceleaf.LaceleafError("invalid_result", f"transcriber {label!r} segment {index} has no text: {item!r:.120}")
        seg_text = item["text"].strip()
        if not seg_text:
            continue
        texts.append(seg_text)
        span = _segment_span(item.get("start"), item.get("end"), duration)
        if span is None or (timed and span[0] < timed[-1]["t0"]):
            in_order = False
        else:
            timed.append({"t0": span[0], "t1": span[1], "text": seg_text})
    if not texts:
        return []
    if in_order:
        return timed
    return [{"t0": 0.0, "t1": duration, "text": " ".join(texts), "timing": "whole"}]


def _check_audio_provider(litellm: Any, model: str, label: str) -> None:
    try:
        provider = litellm.get_llm_provider(model)[1]
    except Exception as exc:
        raise laceleaf.LaceleafError(
            "invalid_argument", f"transcriber {label!r}: LiteLLM does not know the provider of {model!r} ({exc})",
        ) from None
    if provider == "anthropic":   # LiteLLM drops audio parts for Anthropic, so the model would never hear the audio
        raise laceleaf.LaceleafError("invalid_argument", f"transcriber {label!r}: LiteLLM sends no audio to Anthropic models")


def _litellm_transcriber(model: str) -> Callable[..., list[dict[str, Any]]]:
    """The `"litellm:<model>"` transcriber: it sends the audio as a 16 kHz mono WAV `input_audio` part (LiteLLM's
    OpenAI-style audio part, which it turns into inline audio data for Gemini) and asks for timed segments.
    Provider keys and endpoints come from LiteLLM's usual environment variables."""
    label = f"{LITELLM_ENGINE_PREFIX}{model}"
    litellm = import_optional(
        "litellm", f"transcriber {label!r} needs litellm. Install it with python -m pip install 'laceleaf[llm]'.",
    )
    if not model.strip():
        raise laceleaf.LaceleafError(
            "invalid_argument", f"transcriber {label!r} needs a model, e.g. 'litellm:gemini/gemini-2.5-flash'",
        )
    _check_audio_provider(litellm, model, label)
    response_format = _timed_segments_response_format(litellm, model)
    max_tokens = model_max_tokens(litellm, model)

    def litellm_transcribe(
        audio: str | np.ndarray, *, language: str | None = None, hotwords: str | None = None,
    ) -> list[dict[str, Any]]:
        samples = audio if isinstance(audio, np.ndarray) else decode_audio_16k_mono(audio)
        duration = len(samples) / 16000.0
        if duration <= 0.0:
            return []
        offline_mod.check_litellm_offline(model, None, op=f"transcribe_audio(engine={label!r})")
        extra = ""
        if language is not None:
            extra += f" The speech is in {language}."
        if hotwords is not None:
            extra += f" Names and terms it may contain, spelled as they should be written: {hotwords}."
        wav = io.BytesIO()
        write_wav_16k(wav, samples)
        content = [
            {"type": "text", "text": _LITELLM_ASR_PROMPT.format(duration=duration, extra=extra)},
            {"type": "input_audio", "input_audio": {"data": base64.b64encode(wav.getvalue()).decode("ascii"), "format": "wav"}},
        ]
        kwargs: dict[str, Any] = {
            "model": model, "messages": [{"role": "user", "content": content}], "temperature": 0, "drop_params": True,
        }
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        if response_format is not None:
            kwargs["response_format"] = response_format
        try:
            response = request(litellm, **kwargs)
        except Exception as exc:
            if not type(exc).__module__.startswith("litellm"):
                raise
            raise laceleaf.LaceleafError("tool_error", f"transcriber {label!r} failed: {exc}") from None
        return _decode_timed_segments(
            completion_text(response, f"transcriber {label!r}", subject="audio"), duration, label,
        )

    litellm_transcribe.accepts_audio = True  # type: ignore[attr-defined]
    return litellm_transcribe


def _validate_segments(raw_segments: Any, engine_name: str) -> list[dict[str, Any]]:
    if not isinstance(raw_segments, Sequence) or isinstance(raw_segments, (str, bytes, bytearray)):
        raise laceleaf.LaceleafError("invalid_result", f"transcriber {engine_name!r} must return a sequence of segment dicts")
    out: list[dict[str, Any]] = []
    for item in raw_segments:
        if not isinstance(item, dict) or not isinstance(item.get("text"), str):
            raise laceleaf.LaceleafError(
                "invalid_result",
                f"transcriber {engine_name!r} segment must be {{'t0': float, 't1': float, 'text': str}}",
            )
        raw_t0, raw_t1 = item.get("t0"), item.get("t1")
        if (
            isinstance(raw_t0, bool)
            or isinstance(raw_t1, bool)
            or not isinstance(raw_t0, (int, float))
            or not isinstance(raw_t1, (int, float))
        ):
            raise laceleaf.LaceleafError(
                "invalid_result",
                f"transcriber {engine_name!r} segment t0/t1 must be finite numbers, got ({raw_t0!r}, {raw_t1!r})",
            )
        t0, t1 = float(raw_t0), float(raw_t1)
        if not (math.isfinite(t0) and math.isfinite(t1) and 0.0 <= t0 < t1):
            raise laceleaf.LaceleafError(
                "invalid_result",
                f"transcriber {engine_name!r} returned invalid segment time range [{t0!r}, {t1!r})",
            )
        timing = item.get("timing", "segments")
        if timing not in ("segments", "whole"):
            raise laceleaf.LaceleafError(
                "invalid_result", f"transcriber {engine_name!r} segment timing must be 'segments' or 'whole', not {timing!r}",
            )
        text = item["text"].strip()
        if text:
            out.append({"t0": t0, "t1": t1, "text": text, "timing": timing})
    return out


def _run_transcriber(entry: EngineEntry, file: laceleaf.File | laceleaf.Clip, kwargs: dict[str, Any]) -> Any:
    """The engine's raw segments for a File, or for a Clip its `[t0, t1)` decoded alone."""
    if isinstance(file, laceleaf.File):
        return entry.fn(file.path, **kwargs)
    audio = decode_audio_16k_mono(file.path, file.t0, file.t1)
    if getattr(entry.fn, "accepts_audio", False):
        return entry.fn(audio, **kwargs)
    with tempfile.TemporaryDirectory(prefix="laceleaf-clip-") as tmp:
        wav = Path(tmp) / "clip.wav"
        write_wav_16k(wav, audio)
        return entry.fn(str(wav), **kwargs)


@laceleaf.tool(
    columns={"segment": int, "t0": float, "t1": float, "text": str, "timing": str, "method": str},
    name="transcribe_audio",
    tag=_REGISTRY.version_tag_fn(_ASR_TOOL_VERSION, default="faster-whisper"),
    paid=lambda settings: _transcriber_is_hosted(settings.get("engine", "faster-whisper")),
)
def _transcribe_audio_tool(
    file: laceleaf.File | laceleaf.Clip,
    *,
    engine: str | TranscriberRef = "faster-whisper",
    model: str | None = None,
    language: str | None = None,
    hotwords: str | Sequence[str] | None = None,
    cpu_threads: int | None = None,
) -> list[dict[str, Any]]:
    if not isinstance(file, (laceleaf.File, laceleaf.Clip)):
        raise laceleaf.LaceleafError("invalid_argument", "transcribe_audio must be run over File or Clip units")
    entry = _REGISTRY.get(engine)
    if cpu_threads is None and isinstance(engine, TranscriberRef):
        cpu_threads = engine.cpu_threads
    normalized_hotwords = _check_transcriber_options(entry, model, language, hotwords, cpu_threads)
    clip = isinstance(file, laceleaf.Clip)
    if file.duration is None or file.duration <= 0.0:
        return []
    offset, dur = (file.t0, file.t1) if isinstance(file, laceleaf.Clip) else (0.0, float(file.duration))
    effective_model = model if model is not None else (DEFAULT_WHISPER_MODEL if entry.name == "faster-whisper" else None)
    options = {
        "model": effective_model,
        "language": language,
        "hotwords": normalized_hotwords,
        "cpu_threads": cpu_threads,
    }
    kwargs = {k: v for k, v in options.items() if v is not None and k in entry.options}
    engine_label = f"{entry.name} ({effective_model})" if effective_model else entry.name
    _log.info("transcribe_audio: %s (%.1f s) with %s", file.file, float(file.duration), engine_label)
    started = time.monotonic()
    token = _CURRENT_FILE.set(file.file)
    try:
        with heartbeat(
            _log,
            lambda elapsed: f"transcribe_audio: {file.file} still running ({elapsed:.0f} s; keep it running)",
            interval_s=_PROGRESS_LOG_EVERY_S,
        ) as hb:
            hb_token = _CURRENT_HEARTBEAT.set(hb)
            try:
                segments = _validate_segments(_run_transcriber(entry, file, kwargs), entry.name)
            finally:
                _CURRENT_HEARTBEAT.reset(hb_token)
    finally:
        _CURRENT_FILE.reset(token)
    results: list[dict[str, Any]] = []
    for idx, seg in enumerate(segments):
        if seg["timing"] == "whole":
            t0, t1 = offset if clip else 0.0, dur
        elif clip:   # absolute file times, rounded, then held inside the clip's own [t0, t1] floats
            t0 = min(max(round(seg["t0"] + offset, 6), offset), dur)
            t1 = min(max(round(seg["t1"] + offset, 6), offset), dur)
        else:
            t0, t1 = min(seg["t0"], dur), min(seg["t1"], dur)
        if not (0.0 <= t0 < t1):
            continue
        results.append(
            {
                "key": f"{idx:06d}",
                "segment": idx,
                "t0": t0,
                "t1": t1,
                "text": seg["text"],
                "timing": seg["timing"],
                "method": f"asr:{entry.name}",
                "cite": file.cite(seg["text"], t0=t0, t1=t1),
            }
        )
    _log.info("transcribe_audio: %s done in %.1f s (%s)", file.file, time.monotonic() - started, _segments(len(results)))
    return results


def _configure_transcribe_audio(bound: dict[str, Any]) -> ConfiguredTool:
    entry, ref = _REGISTRY.bind(bound.get("engine", "faster-whisper"))
    cpu_threads = bound.pop("cpu_threads", None)
    hotwords = _check_transcriber_options(
        entry, bound.get("model"), bound.get("language"), bound.get("hotwords"), cpu_threads
    )
    if hotwords is None:
        bound.pop("hotwords", None)
    else:
        bound["hotwords"] = hotwords
    bound["engine"] = replace(ref, cpu_threads=cpu_threads) if cpu_threads is not None else ref
    return ConfiguredTool(fn=_transcribe_audio_tool.fn, settings=bound)


transcribe_audio = wrap_bound_tool(
    _transcribe_audio_tool,
    _configure_transcribe_audio,
    name="transcribe_audio",
    doc=(
        "Configure or run audio/video transcription over Files or Clips with TimeRange citations. Needs `laceleaf[audio]`.\n\n"
        '    b.run(laceleaf_tools.transcribe_audio, over="audio", into="transcripts")\n'
        '    row = b["transcripts"].rows()[0]\n'
        "    # {'file': 'hearing.wav', 'segment': 0, 't0': 0.0, 't1': 4.2,\n"
        "    #  'text': 'The council approved the harbor repair.', 'unit_ref': 'transcripts:1.0', ...}\n"
        '    hits = b["transcripts"].search(q, snippets=True).rows()\n'
        "    # ui.handle_http serves /laceleaf/file/... (HTTP Range) and /laceleaf/peaks/...; laceleaf.ui provides <laceleaf-player>.\n\n"
        "Writes one row per segment: `file, segment, t0, t1, text, timing, method` (`asr:<engine>`), each cited by its "
        "time range. `engine=\"litellm:<model>\"` (such as `\"litellm:gemini/gemini-2.5-flash\"`) sends the audio to a "
        "hosted LiteLLM model instead of the local default; when its reply lacks usable segment times the text is kept "
        "as one row over the whole recording with `timing='whole'` (otherwise `'segments'`). Pass `hotwords=` with names or terms the recording is likely to contain (a list, or one "
        "comma-separated string; 5 to 25 works best, exact casing, no honorifics) so they are spelled right. "
        "Pass `cpu_threads=` to set Whisper CPU threads (0 uses its native default)."
    ),
)
