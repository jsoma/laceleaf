"""Bundled page OCR tool defaulting to RapidOCR with typed line and word boxes, rendering pages in memory.

Install the engine with `python -m pip install 'laceleaf[ocr]'`, which brings RapidOCR, ONNX Runtime and rapid-orientation.
RapidOCR runs its default multi-script ONNX model when `lang=None` (or a language-specific model when `lang=` is set) and downloads
ONNX model weights on first run unless already present in the local RapidOCR cache.

An OCR engine is `fn(image: PIL.Image.Image, **opts) -> lines`: it reads one image and returns a list of
`{"text", "x0", "y0", "x1", "y1"}` dicts with boxes normalized to that image (optionally including a `"words"`
list of word boxes in the same shape), or a string / `{"text"}`-only lines when it has no geometry. The tool renders the page at the requested dpi, crops regions and embedded
images, turns the image upright for `auto_rotate=True`, maps the boxes back to page coordinates, and runs the
embedded-text gate.
"""
from __future__ import annotations

import base64
import contextlib
import functools
import importlib.util
import inspect
import io
import json
import logging
import math
import os
import re
import shutil
import statistics
import sys
import tempfile
import threading
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any

from PIL import Image

import laceleaf
from laceleaf import ConfiguredTool
from laceleaf import offline as offline_mod
from laceleaf.errors import import_optional
from laceleaf.media.blobs import IMAGE_SUFFIXES, OcrGateDecision, ensure, pdf_page_ocr_gate
from laceleaf.media.byte_facts import blob_fact
from laceleaf.pdfs.garbled import is_garbled
from laceleaf.pdfs.words import Rect
from laceleaf.schema import LINES_COLUMN_TYPE
from laceleaf.units import _parse_finite_float
from laceleaf.units.region_geometry import remap_crop_rect_to_page

from .._common._llm import completion_text, model_max_tokens, request
from .._common._ocr_lines import match_prepared_line_index_groups, prepare_ocr_lines
from .._common._registry import EngineEntry, EngineRef, EngineRegistry, wrap_bound_tool
from ._pdf import (
    PageOcrPrep,
    extract_region_embedded_words,
    inspect_page_for_ocr,
    inspect_page_for_text,
    pdf_text_matches,
)
from ._vision_boxes import GEMINI as GEMINI_BOXES
from ._vision_boxes import BoxDialect, box_dialect, box_instruction, decode_box, send_size

_OCR_TOOL_VERSION: str = "14"
_PAGE_TEXT_TOOL_VERSION: str = "4"

_INSTALL_OCR_HINT: str = (
    "The 'rapidocr' OCR engine needs rapidocr and onnxruntime. Install them with python -m pip install 'laceleaf[ocr]'. "
    "The first run downloads RapidOCR's ONNX models unless they are cached."
)
_INSTALL_ORIENTATION_HINT: str = (
    "Automatic page rotation needs rapid-orientation. Install it with python -m pip install 'laceleaf[ocr]'."
)
_INSTALL_ORIENTATION_PY313_HINT: str = (
    "Automatic page rotation needs rapid-orientation, which is not installed by laceleaf[ocr] on Python 3.13+. "
    "Pass auto_rotate=False, use Python < 3.13, or install rapid-orientation separately if available."
)


_MAX_DEFAULT_CPU_THREADS: int = 4


@dataclass(frozen=True, slots=True)
class OcrEngineRef(EngineRef):
    """Fingerprintable OCR engine identity passed into tool settings so engine updates participate in Laceleaf recipes."""

    # CPU threads tune execution without changing the saved recipe.
    cpu_threads: int | None = None

    def __laceleaf_portable_kwargs__(self) -> dict[str, Any] | None:
        out: dict[str, Any] = {"engine": self.name}
        if self.cpu_threads is not None:
            out["cpu_threads"] = self.cpu_threads
        return out


_ENGINE_OPTIONS: frozenset[str] = frozenset({"lang", "cpu_threads", "auto_rotate"})
LITELLM_ENGINE_PREFIX = "litellm:"


def _ocr_engine_is_hosted(engine: Any) -> bool:
    """Whether an `ocr_pages` engine setting (a name or an `OcrEngineRef`) calls a hosted model per page."""
    name = engine.name if isinstance(engine, EngineRef) else engine
    return isinstance(name, str) and name.startswith(LITELLM_ENGINE_PREFIX)


class _OcrEngineRegistry(EngineRegistry[OcrEngineRef]):
    """The OCR engine registry, which also resolves `"litellm:<model>"` names to a vision-model engine on first use."""

    __slots__ = ()

    def get(self, engine: str | OcrEngineRef) -> EngineEntry:
        name = engine.name if isinstance(engine, OcrEngineRef) else engine
        if isinstance(name, str) and name.startswith(LITELLM_ENGINE_PREFIX) and self.lookup(name) is None:
            self.register(name, _litellm_ocr_engine(name.removeprefix(LITELLM_ENGINE_PREFIX)), version="3")
        return super().get(engine)


_REGISTRY: _OcrEngineRegistry = _OcrEngineRegistry(
    label="OCR engine",
    allowed_options=_ENGINE_OPTIONS,
    ref_type=OcrEngineRef,
)
_RAPIDOCR_LOCK = threading.Lock()
_RAPIDOCR_LOG_LOCK = threading.Lock()
_RAPID_ORIENTATION_LOCK = threading.Lock()


def _orientation_transpose(rot: int) -> Image.Transpose | None:
    if rot == 90:
        return Image.Transpose.ROTATE_90
    if rot == 180:
        return Image.Transpose.ROTATE_180
    if rot == 270:
        return Image.Transpose.ROTATE_270
    return None


def _orientation_hint() -> str:
    return _INSTALL_ORIENTATION_PY313_HINT if sys.version_info >= (3, 13) else _INSTALL_ORIENTATION_HINT


def _check_cpu_threads(cpu_threads: Any) -> int | None:
    if cpu_threads is None:
        return None
    if type(cpu_threads) is not int or cpu_threads < 1:
        raise laceleaf.LaceleafError(
            "invalid_argument",
            f"cpu_threads must be a positive integer or None, not {cpu_threads!r}",
        )
    return cpu_threads


def _resolve_rapidocr_threads(cpu_threads: int | None) -> int:
    checked = _check_cpu_threads(cpu_threads)
    if checked is not None:
        return checked
    raw = os.environ.get("ORT_NUM_THREADS")
    if raw is not None and raw.strip():
        try:
            parsed = int(raw.strip())
        except ValueError:
            parsed = 0
        if parsed < 1:
            raise laceleaf.LaceleafError(
                "invalid_argument",
                f"ORT_NUM_THREADS must be a positive integer, not {raw!r}",
            )
        return parsed
    return min(_MAX_DEFAULT_CPU_THREADS, os.cpu_count() or 1)


_RAPIDOCR_LANG_ALIASES: Mapping[str, str] = MappingProxyType({
    "ch": "ch",
    "zh": "ch",
    "zho": "ch",
    "chi": "ch",
    "chinese": "ch",
    "zh-cn": "ch",
    "zh-hans": "ch",
    "chinese_cht": "chinese_cht",
    "chinese-cht": "chinese_cht",
    "zh-tw": "chinese_cht",
    "zh-hk": "chinese_cht",
    "zh-hant": "chinese_cht",
    "en": "en",
    "eng": "en",
    "english": "en",
    "japan": "japan",
    "ja": "japan",
    "jp": "japan",
    "jpn": "japan",
    "japanese": "japan",
    "latin": "latin",
    "fr": "latin",
    "fra": "latin",
    "fre": "latin",
    "french": "latin",
    "de": "latin",
    "deu": "latin",
    "ger": "latin",
    "german": "latin",
    "es": "latin",
    "spa": "latin",
    "spanish": "latin",
    "pt": "latin",
    "por": "latin",
    "portuguese": "latin",
    "it": "latin",
    "ita": "latin",
    "italian": "latin",
    "nl": "latin",
    "dutch": "latin",
    "pl": "latin",
    "polish": "latin",
    "tr": "latin",
    "tur": "latin",
    "turkish": "latin",
    "vi": "latin",
    "vietnamese": "latin",
    "id": "latin",
    "indonesian": "latin",
    "arabic": "arabic",
    "ar": "arabic",
    "ara": "arabic",
    "fa": "arabic",
    "fas": "arabic",
    "per": "arabic",
    "persian": "arabic",
    "farsi": "arabic",
    "cyrillic": "cyrillic",
    "ru": "cyrillic",
    "rus": "cyrillic",
    "russian": "cyrillic",
    "uk": "cyrillic",
    "ukr": "cyrillic",
    "ukrainian": "cyrillic",
    "bg": "cyrillic",
    "bulgarian": "cyrillic",
    "sr": "cyrillic",
    "serbian": "cyrillic",
    "be": "cyrillic",
    "belarusian": "cyrillic",
    "kk": "cyrillic",
    "kazakh": "cyrillic",
    "eslav": "eslav",
    "devanagari": "devanagari",
    "hi": "devanagari",
    "hin": "devanagari",
    "hindi": "devanagari",
    "mr": "devanagari",
    "marathi": "devanagari",
    "ne": "devanagari",
    "nepali": "devanagari",
    "sa": "devanagari",
    "sanskrit": "devanagari",
    "korean": "korean",
    "ko": "korean",
    "kor": "korean",
    "ka": "ka",
    "kn": "ka",
    "kan": "ka",
    "kannada": "ka",
    "th": "th",
    "tha": "th",
    "thai": "th",
    "el": "el",
    "ell": "el",
    "gre": "el",
    "greek": "el",
    "ta": "ta",
    "tam": "ta",
    "tamil": "ta",
    "te": "te",
    "tel": "te",
    "telugu": "te",
})
_RTL_LANGS: frozenset[str] = frozenset({"arabic"})
_MIRROR_BRACKETS: Mapping[int, int] = MappingProxyType(str.maketrans("()[]{}<>«»‹›", ")(][}{><»«›‹"))
_LTR_INTRA_CHARS: frozenset[str] = frozenset(",./-:_%'’\u066c\u066b")
_LTR_NUMBER_SUFFIXES: frozenset[str] = frozenset("%\u066a")
_LTR_INLINE_JOIN_CHARS: frozenset[str] = frozenset(" \t,.;:/-_&+'’")


def normalize_rapidocr_lang(lang: str) -> str:
    """Map an ISO code, language name, or RapidOCR LangRec key to RapidOCR's canonical recognition language."""
    key = lang.strip().lower().replace("_", "-")
    canonical = _RAPIDOCR_LANG_ALIASES.get(key) or _RAPIDOCR_LANG_ALIASES.get(lang.strip().lower())
    if canonical is None:
        supported = ", ".join(sorted(set(_RAPIDOCR_LANG_ALIASES.values())))
        raise laceleaf.LaceleafError(
            "invalid_argument",
            f"RapidOCR does not have a recognition model for lang={lang!r} (supported: {supported})",
        )
    return canonical


def _has_rtl_chars(text: str) -> bool:
    return any(unicodedata.bidirectional(ch) in ("AL", "R") for ch in text)


def _is_ltr_core_char(ch: str) -> bool:
    bidi = unicodedata.bidirectional(ch)
    if bidi == "L":
        return True
    return bidi in ("EN", "AN") and unicodedata.category(ch) == "Nd"


def _is_digit_char(ch: str) -> bool:
    return unicodedata.category(ch) == "Nd"


def _iter_ltr_runs(text: str) -> list[tuple[int, int]]:
    """Locate maximal LTR/numeric spans (including multi-word LTR phrases) in visual-LTR text."""
    atoms: list[tuple[int, int]] = []
    n = len(text)
    i = 0
    while i < n:
        if not _is_ltr_core_char(text[i]):
            i += 1
            continue
        start = i
        last_was_digit = _is_digit_char(text[i])
        i += 1
        while i < n:
            ch = text[i]
            if _is_ltr_core_char(ch):
                last_was_digit = _is_digit_char(ch)
                i += 1
            elif unicodedata.bidirectional(ch) == "NSM":
                i += 1
            elif (ch in _LTR_NUMBER_SUFFIXES and last_was_digit) or (
                ch in _LTR_INTRA_CHARS and i + 1 < n and _is_ltr_core_char(text[i + 1])
            ):
                last_was_digit = False
                i += 1
            else:
                break
        atoms.append((start, i))
    if not atoms:
        return []
    runs: list[tuple[int, int]] = [atoms[0]]
    for start, end in atoms[1:]:
        prev_start, prev_end = runs[-1]
        gap = text[prev_end:start]
        if gap and all(ch in _LTR_INLINE_JOIN_CHARS for ch in gap):
            runs[-1] = (prev_start, end)
        else:
            runs.append((start, end))
    return runs


def _reverse_visual_in_rtl_context(text: str) -> str:
    """Reverse visual-LTR text under RTL base direction while keeping LTR runs forward and mirroring brackets."""
    if not text:
        return text
    parts: list[str] = []
    pos = 0
    for start, end in _iter_ltr_runs(text):
        if start > pos:
            parts.append(text[pos:start][::-1].translate(_MIRROR_BRACKETS))
        parts.append(text[start:end])
        pos = end
    if pos < len(text):
        parts.append(text[pos:][::-1].translate(_MIRROR_BRACKETS))
    return "".join(reversed(parts)).strip()


def _reverse_rtl_visual_text(text: str) -> str:
    """Convert visual-LTR Arabic/Persian CTC OCR text to logical RTL order while keeping LTR digits/Latin forward."""
    if not text or not _has_rtl_chars(text):
        return text
    return _reverse_visual_in_rtl_context(text)


def _rapidocr_package_models_dir(rapidocr_mod: Any) -> Path | None:
    mod_file = getattr(rapidocr_mod, "__file__", None)
    if not mod_file:
        return None
    models_dir = Path(mod_file).resolve().parent / "models"
    return models_dir if models_dir.is_dir() else None


def _rapidocr_cache_dir(rapidocr_mod: Any) -> Path:
    """Return RapidOCR's writable local model cache directory, falling back to user cache if needed."""
    mod_file = getattr(rapidocr_mod, "__file__", None)
    if mod_file:
        pkg_models = Path(mod_file).resolve().parent / "models"
        with contextlib.suppress(OSError):
            pkg_models.mkdir(parents=True, exist_ok=True)
            if os.access(pkg_models, os.W_OK):
                return pkg_models
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg) if xdg else (Path.home() / ".cache")
    fallback = base / "laceleaf" / "rapidocr"
    fallback.mkdir(parents=True, exist_ok=True)
    return fallback


def _compute_rapidocr_rec_spec(canonical: str) -> dict[str, Any] | None:
    from rapidocr import EngineType, LangRec, ModelType, OCRVersion
    from rapidocr.inference_engine.base import FileInfo, InferSession
    from rapidocr.utils.typings import TaskType

    try:
        lang_enum = LangRec(canonical)
    except ValueError as exc:
        raise laceleaf.LaceleafError("invalid_argument", f"unsupported RapidOCR recognition language {canonical!r}") from exc
    versions = [v for n in ("PPOCRV6", "PPOCRV5", "PPOCRV4") if (v := getattr(OCRVersion, n, None)) is not None]
    model_types = [m for n in ("SMALL", "MOBILE", "SERVER") if (m := getattr(ModelType, n, None)) is not None]
    with _RAPIDOCR_LOG_LOCK:
        rapid_logger: Any = None
        prev_level: int | None = None
        with contextlib.suppress(Exception):
            from rapidocr.utils.log import logger as rapid_logger

            prev_level = rapid_logger.level
            rapid_logger.setLevel(logging.CRITICAL)
        try:
            for ver in versions:
                for mt in model_types:
                    try:
                        spec = InferSession.get_model_url(
                            FileInfo(EngineType.ONNXRUNTIME, ver, TaskType.REC, lang_enum, mt)
                        )
                    except ValueError:
                        continue
                    if spec:
                        return dict(spec)
        finally:
            if rapid_logger is not None and prev_level is not None:
                rapid_logger.setLevel(prev_level)
    return None


@functools.lru_cache(maxsize=32)
def _cached_rapidocr_rec_spec(infer_session_cls: Any, canonical: str) -> Mapping[str, Any] | None:
    _ = infer_session_cls
    spec = _compute_rapidocr_rec_spec(canonical)
    return MappingProxyType(spec) if spec is not None else None


def _rapidocr_rec_spec_for_lang(rapidocr_mod: Any, rec_lang: str) -> dict[str, Any] | None:
    _ = rapidocr_mod
    try:
        from rapidocr.inference_engine.base import InferSession
    except Exception:
        return None
    canonical = normalize_rapidocr_lang(rec_lang)
    try:
        hash(InferSession)
    except TypeError:
        return _compute_rapidocr_rec_spec(canonical)
    cached = _cached_rapidocr_rec_spec(InferSession, canonical)
    return dict(cached) if cached is not None else None


def _compute_default_rapidocr_specs(
    rapidocr_mod: Any, loader: Callable[..., Any], canonical_lang: str | None,
) -> dict[str, dict[str, Any]]:
    from rapidocr.inference_engine.base import FileInfo, InferSession

    cfg = loader(None, None, None) if len(inspect.signature(loader).parameters) >= 3 else loader(None, None)
    specs: dict[str, dict[str, Any]] = {}
    for role in ("Det", "Cls", "Rec"):
        sec = getattr(cfg, role, None)
        if sec is None:
            continue
        if role == "Rec" and canonical_lang is not None:
            lang_spec = _rapidocr_rec_spec_for_lang(rapidocr_mod, canonical_lang)
            if lang_spec is None:
                raise laceleaf.LaceleafError(
                    "invalid_argument", f"no RapidOCR ONNX recognition model for language {canonical_lang!r}",
                )
            specs[role] = lang_spec
            continue
        info = FileInfo(
            engine_type=sec.engine_type,
            ocr_version=sec.ocr_version,
            task_type=sec.task_type,
            lang_type=sec.lang_type,
            model_type=sec.model_type,
        )
        specs[role] = dict(InferSession.get_model_url(info))
    return specs


@functools.lru_cache(maxsize=32)
def _cached_default_rapidocr_specs(
    rapidocr_mod: Any,
    loader: Callable[..., Any],
    canonical_lang: str | None,
) -> Mapping[str, Mapping[str, Any]]:
    specs = _compute_default_rapidocr_specs(rapidocr_mod, loader, canonical_lang)
    return MappingProxyType({role: MappingProxyType(spec) for role, spec in specs.items()})


def _default_rapidocr_specs(rapidocr_mod: Any, *, rec_lang: str | None = None) -> dict[str, dict[str, Any]]:
    """Return RapidOCR's default `{Det, Cls, Rec}` model URL/SHA specs, optionally overriding `Rec` for `rec_lang`."""
    try:
        from rapidocr.inference_engine.base import InferSession as _InferSession
    except Exception:
        return {}
    _ = _InferSession
    loader = getattr(getattr(rapidocr_mod, "RapidOCR", None), "_load_config", None)
    if not callable(loader):
        return {}
    canonical = normalize_rapidocr_lang(rec_lang) if rec_lang is not None else None
    try:
        hash((rapidocr_mod, loader))
    except TypeError:
        return _compute_default_rapidocr_specs(rapidocr_mod, loader, canonical)
    cached = _cached_default_rapidocr_specs(rapidocr_mod, loader, canonical)
    return {role: dict(spec) for role, spec in cached.items()}


def _find_local_rapidocr_file(search_dir: Path, expected_name: str | None, role: str, *, allow_glob: bool) -> Path | None:
    if expected_name:
        exact = search_dir / expected_name
        if exact.is_file():
            return exact
    if not allow_glob or not search_dir.is_dir():
        return None
    matches = sorted(p for p in search_dir.glob(f"*{role.lower()}*.onnx") if p.is_file())
    return matches[0] if len(matches) == 1 else None


def _collect_local_rapidocr_files(
    search_dir: Path,
    specs: Mapping[str, Mapping[str, Any]],
    *,
    allow_glob: bool,
) -> tuple[dict[str, str], list[str]]:
    resolved: dict[str, str] = {}
    missing: list[str] = []
    for role in ("Det", "Cls", "Rec"):
        spec = specs.get(role) or {}
        url = spec.get("model_dir")
        expected = Path(str(url)).name if url else None
        hit = _find_local_rapidocr_file(search_dir, expected, role, allow_glob=allow_glob)
        if hit is None:
            missing.append(expected or f"{role}.onnx")
            continue
        resolved[f"{role}.model_path"] = str(hit)
        dict_url = (spec.get("default_dict_url") or spec.get("dict_url")) if role == "Rec" else None
        if dict_url:
            dict_file = search_dir / Path(str(dict_url)).name
            if dict_file.is_file():
                resolved["Rec.rec_keys_path"] = str(dict_file)
            else:
                missing.append(Path(str(dict_url)).name)
    return resolved, missing


def _resolve_local_rapidocr_params(
    rapidocr_mod: Any,
    *,
    require_local: bool,
    rec_lang: str | None = None,
) -> tuple[tuple[str, str], ...]:
    """Resolve explicit local `Det/Cls/Rec.model_path` params so RapidOCR skips network checks when files exist."""
    override_dir = (
        (offline_mod.model_dir("rapidocr", rec_lang) or offline_mod.model_dir("rapidocr"))
        if rec_lang is not None
        else offline_mod.model_dir("rapidocr")
    )
    search_dir = override_dir if override_dir is not None else _rapidocr_package_models_dir(rapidocr_mod)
    if search_dir is None:
        if require_local:
            hint_spec = f"rapidocr:{rec_lang}" if rec_lang else "rapidocr"
            raise laceleaf.LaceleafError(
                "offline",
                f"RapidOCR models are not cached locally; run `laceleaf models prefetch <dir> {hint_spec}` "
                "or set LACELEAF_MODELS_DIR / LACELEAF_MODEL_RAPIDOCR",
            )
        return ()
    specs = _default_rapidocr_specs(rapidocr_mod, rec_lang=rec_lang)
    if not specs:
        if require_local:
            raise laceleaf.LaceleafError(
                "offline",
                "could not inspect RapidOCR model manifest to verify local weights in offline mode",
            )
        if override_dir is None:
            return ()
    resolved, missing = _collect_local_rapidocr_files(
        search_dir, specs, allow_glob=(override_dir is not None and rec_lang is None),
    )
    if missing:
        if override_dir is not None:
            raise laceleaf.LaceleafError(
                "invalid_argument",
                f"RapidOCR model directory {override_dir} is missing required file(s): {', '.join(missing)}",
            )
        if require_local:
            hint_spec = f"rapidocr:{rec_lang}" if rec_lang else "rapidocr"
            raise laceleaf.LaceleafError(
                "offline",
                f"RapidOCR model(s) not cached locally ({', '.join(missing)}); "
                f"run `laceleaf models prefetch <dir> {hint_spec}` or set LACELEAF_MODELS_DIR / LACELEAF_MODEL_RAPIDOCR",
            )
        return ()
    return tuple(sorted(resolved.items()))


def _download_rapidocr_file(file_url: str, save_path: Path, *, sha256: str | None = None) -> None:
    """Download one RapidOCR model or dictionary file to `save_path` using RapidOCR's downloader."""
    from rapidocr.utils.download_file import DownloadFile, DownloadFileInput
    from rapidocr.utils.log import logger as rapid_logger

    DownloadFile.run(
        DownloadFileInput(file_url=file_url, sha256=sha256, save_path=save_path, logger=rapid_logger)
    )


def prefetch_rapidocr_models(dest_dir: Path, *, rec_lang: str | None = None) -> list[Path]:
    """Download or copy RapidOCR's default `Det`/`Cls`/`Rec` ONNX files (or a language-specific `Rec`) into `dest_dir`."""
    rapidocr_mod = import_optional("rapidocr", _INSTALL_OCR_HINT)
    specs = _default_rapidocr_specs(rapidocr_mod, rec_lang=rec_lang)
    if not specs:
        raise laceleaf.LaceleafError("tool_error", "could not inspect RapidOCR default model manifest")
    pkg_models = _rapidocr_package_models_dir(rapidocr_mod)
    dest_dir.mkdir(parents=True, exist_ok=True)
    staged: list[Path] = []
    for role in ("Det", "Cls", "Rec"):
        spec = specs.get(role)
        if not spec or not spec.get("model_dir"):
            continue
        url = str(spec["model_dir"])
        name = Path(url).name
        target = dest_dir / name
        pkg_hit = (pkg_models / name) if pkg_models is not None else None
        if not target.is_file():
            if pkg_hit is not None and pkg_hit.is_file():
                shutil.copy2(pkg_hit, target)
            else:
                _download_rapidocr_file(url, target, sha256=spec.get("SHA256"))
        staged.append(target)
        dict_url = (spec.get("default_dict_url") or spec.get("dict_url")) if role == "Rec" else None
        if dict_url:
            dict_name = Path(str(dict_url)).name
            dict_target = dest_dir / dict_name
            if not dict_target.is_file():
                dict_pkg_hit = (pkg_models / dict_name) if pkg_models is not None else None
                if dict_pkg_hit is not None and dict_pkg_hit.is_file():
                    shutil.copy2(dict_pkg_hit, dict_target)
                else:
                    _download_rapidocr_file(str(dict_url), dict_target)
            staged.append(dict_target)
    return staged


def _prefetch_rapidocr(dest_dir: Path, variant: str | None) -> None:
    prefetch_rapidocr_models(dest_dir, rec_lang=variant)


laceleaf.register_model("rapidocr", _prefetch_rapidocr)


@functools.lru_cache(maxsize=4)
def _rapidocr_engine(threads: int, model_params: tuple[tuple[str, str], ...] = ()) -> Any:
    import_optional("onnxruntime", _INSTALL_OCR_HINT)
    rapidocr_mod = import_optional("rapidocr", _INSTALL_OCR_HINT)
    params: dict[str, Any] = {
        "EngineConfig.onnxruntime.intra_op_num_threads": threads,
        "EngineConfig.onnxruntime.inter_op_num_threads": 1,
    }
    resolved = model_params or _resolve_local_rapidocr_params(rapidocr_mod, require_local=offline_mod.is_offline())
    params.update(resolved)
    return rapidocr_mod.RapidOCR(params=params)


def _rapidocr_rec_cache_targets(rapidocr_mod: Any, canonical: str) -> tuple[dict[str, Any], Path, Path | None]:
    """`(spec, model path, dictionary path or None)` for a language's rec model in RapidOCR's cache."""
    spec = _rapidocr_rec_spec_for_lang(rapidocr_mod, canonical)
    if not spec or not spec.get("model_dir"):
        raise laceleaf.LaceleafError("invalid_argument", f"no RapidOCR ONNX recognition model for language {canonical!r}")
    cache_dir = _rapidocr_cache_dir(rapidocr_mod)
    dict_url = spec.get("default_dict_url") or spec.get("dict_url")
    dict_target = cache_dir / Path(str(dict_url)).name if dict_url else None
    return spec, cache_dir / Path(str(spec["model_dir"])).name, dict_target


def installed_rapidocr_model(rec_lang: str | None = None) -> str | None:
    """The file name of the recognition model `_get_rapidocr(rec_lang=...)` would load without a download, or None.

    Same lookup as the loader, under the active offline/models_dir scope: local `Det/Cls/Rec` files in the models
    directory (or RapidOCR's package directory), else a language's rec model and dictionary in RapidOCR's cache.
    The default model (`rec_lang=None`) is RapidOCR's own and always counts as installed.
    """
    rapidocr_mod = import_optional("rapidocr", _INSTALL_OCR_HINT)
    canonical = normalize_rapidocr_lang(rec_lang) if rec_lang is not None else None
    try:
        params = dict(_resolve_local_rapidocr_params(
            rapidocr_mod, require_local=offline_mod.is_offline(), rec_lang=canonical))
    except laceleaf.LaceleafError:
        return None  # offline with no local copy, or a models directory that lacks it: the loader refuses it too
    if "Rec.model_path" in params:
        return Path(params["Rec.model_path"]).name
    if offline_mod.is_offline() and canonical is not None:
        return None  # offline, the loader takes a language model only from local files
    if canonical is None:
        rec = _default_rapidocr_specs(rapidocr_mod).get("Rec") or {}
        return Path(str(rec.get("model_dir") or "default")).name
    try:
        _spec, target, dict_target = _rapidocr_rec_cache_targets(rapidocr_mod, canonical)
    except laceleaf.LaceleafError:
        return None
    return target.name if target.is_file() and (dict_target is None or dict_target.is_file()) else None


def _ensure_rapidocr_rec_model_params(rapidocr_mod: Any, canonical: str) -> tuple[tuple[str, str], ...]:
    """Stage a language-specific ONNX rec model into RapidOCR's cache and return `Rec.model_path` params.

    Passing `Rec.model_path` directly (leaving `Rec.lang_type` unset at default `CH`) avoids RapidOCR's
    optional `python-bidi` RTL dependency check and prevents double-reversing Arabic/Persian lines, keeping
    online and cached/offline execution paths identical.
    """
    spec, target, dict_target = _rapidocr_rec_cache_targets(rapidocr_mod, canonical)
    url = str(spec["model_dir"])
    if not target.is_file():
        if offline_mod.is_offline():
            raise laceleaf.LaceleafError(
                "offline",
                f"RapidOCR {canonical!r} recognition model is not cached locally; "
                f"run `laceleaf models prefetch <dir> rapidocr:{canonical}` or set LACELEAF_MODELS_DIR / LACELEAF_MODEL_RAPIDOCR",
            )
        _download_rapidocr_file(url, target, sha256=spec.get("SHA256"))
    params: dict[str, str] = {"Rec.model_path": str(target)}
    dict_url = spec.get("default_dict_url") or spec.get("dict_url")
    if dict_url and dict_target is not None:
        if not dict_target.is_file():
            if offline_mod.is_offline():
                raise laceleaf.LaceleafError(
                    "offline",
                    f"RapidOCR {canonical!r} dictionary file is not cached locally; "
                    f"run `laceleaf models prefetch <dir> rapidocr:{canonical}` or set LACELEAF_MODELS_DIR / LACELEAF_MODEL_RAPIDOCR",
                )
            _download_rapidocr_file(str(dict_url), dict_target)
        params["Rec.rec_keys_path"] = str(dict_target)
    return tuple(sorted(params.items()))


def _get_rapidocr(cpu_threads: int | None = None, *, rec_lang: str | None = None) -> Any:
    threads = _resolve_rapidocr_threads(cpu_threads)
    canonical = normalize_rapidocr_lang(rec_lang) if rec_lang is not None else None
    with _RAPIDOCR_LOCK:   # one engine per thread count: building one may download its model files
        import_optional("onnxruntime", _INSTALL_OCR_HINT)
        rapidocr_mod = import_optional("rapidocr", _INSTALL_OCR_HINT)
        is_offline = offline_mod.is_offline()
        override_dir = (
            (offline_mod.model_dir("rapidocr", canonical) if canonical else None)
            or offline_mod.model_dir("rapidocr")
        )
        model_params = _resolve_local_rapidocr_params(
            rapidocr_mod, require_local=is_offline, rec_lang=canonical,
        )
        if not model_params and canonical is not None:
            if is_offline:
                raise laceleaf.LaceleafError(
                    "offline",
                    f"RapidOCR {canonical!r} recognition model is not cached locally; "
                    f"run `laceleaf models prefetch <dir> rapidocr:{canonical}` or set LACELEAF_MODELS_DIR / LACELEAF_MODEL_RAPIDOCR",
                )
            model_params = _ensure_rapidocr_rec_model_params(rapidocr_mod, canonical)
        if not model_params or (canonical is None and override_dir is None):
            return _rapidocr_engine(threads)
        return _rapidocr_engine(threads, model_params)


def _build_rapid_orientation(ori_mod: Any, threads: int) -> Any:
    cls = ori_mod.RapidOrientation
    try:
        accepts_cfg = "cfg_path" in inspect.signature(cls).parameters
    except (TypeError, ValueError):
        accepts_cfg = False
    if not accepts_cfg:
        return cls()
    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = Path(tmpdir) / "cfg.yaml"
        cfg.write_text(
            f"use_cuda: false\nintra_op_num_threads: {threads}\ninter_op_num_threads: 1\n",
            encoding="utf-8",
        )
        return cls(cfg_path=cfg)


@functools.lru_cache(maxsize=2)
def _rapid_orientation_classifier(threads: int) -> Any:
    import_optional("onnxruntime", _INSTALL_OCR_HINT)
    ori_mod = import_optional("rapid_orientation", _orientation_hint())
    return _build_rapid_orientation(ori_mod, threads)


def _get_rapid_orientation(cpu_threads: int | None = None) -> Any:
    threads = _resolve_rapidocr_threads(cpu_threads)
    with _RAPID_ORIENTATION_LOCK:   # one classifier per thread count: building one may download its model
        return _rapid_orientation_classifier(threads)


def _detect_orientation(image: Image.Image, cpu_threads: int | None = None) -> int:
    """Return the CCW rotation in {0, 90, 180, 270} needed to turn `image` upright.

    `RapidOrientation` reports the image's current CW rotation relative to upright (`'0'`, `'90'`, `'180'`, `'270'`);
    undoing a CW rotation of `angle` applies the exact same angle CCW via `PIL.Image.Transpose.ROTATE_<angle>`.
    """
    classifier = _get_rapid_orientation(cpu_threads)
    raw = classifier(image)
    label = raw[0] if isinstance(raw, tuple) else raw
    try:
        angle = int(str(label).strip()) % 360
    except (TypeError, ValueError):
        return 0
    return angle if _orientation_transpose(angle) is not None else 0


def _rapid_orientation_available() -> bool:
    if "rapid_orientation" in sys.modules:
        return sys.modules["rapid_orientation"] is not None
    return importlib.util.find_spec("rapid_orientation") is not None


def _norm_poly(poly: Any, img_w: float, img_h: float) -> list[float] | None:
    xs = [float(pt[0]) for pt in poly]
    ys = [float(pt[1]) for pt in poly]
    x0 = round(max(0.0, min(1.0, min(xs) / img_w)), 5)
    y0 = round(max(0.0, min(1.0, min(ys) / img_h)), 5)
    x1 = round(max(0.0, min(1.0, max(xs) / img_w)), 5)
    y1 = round(max(0.0, min(1.0, max(ys) / img_h)), 5)
    return [x0, y0, x1, y1] if (x0 < x1 and y0 < y1) else None


def _extract_rapidocr_words(raw_word_line: Any, img_w: float, img_h: float) -> list[dict[str, Any]]:
    if not isinstance(raw_word_line, (list, tuple)):
        return []
    words: list[dict[str, Any]] = []
    for entry in raw_word_line:
        if not isinstance(entry, (list, tuple)) or len(entry) < 3:
            continue
        raw_text, _score, poly = entry[0], entry[1], entry[2]
        if not isinstance(raw_text, str) or poly is None:
            continue
        word_text = raw_text.strip()
        if not word_text:
            continue
        try:
            box = _norm_poly(poly, img_w, img_h)
        except (TypeError, ValueError, IndexError):
            box = None
        if box is not None:
            words.append({"text": word_text, "x0": box[0], "y0": box[1], "x1": box[2], "y1": box[3]})
    return words


def _is_join_punct_token(text: str) -> bool:
    return bool(text) and all(ch in _LTR_INLINE_JOIN_CHARS for ch in text)


def _ltr_word_boundaries(text: str) -> tuple[str, str] | None:
    """Return `(leading_punct, trailing_punct)` for a non-RTL word containing LTR/numeric runs, or `None`."""
    if not text or _has_rtl_chars(text):
        return None
    runs = _iter_ltr_runs(text)
    if not runs:
        return None
    return text[:runs[0][0]], text[runs[-1][1]:]


def _reorder_rtl_words(words: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: list[list[dict[str, Any]]] = []
    n = len(words)
    i = 0
    while i < n:
        bounds = _ltr_word_boundaries(words[i]["text"])
        if bounds is None:
            text = _reverse_visual_in_rtl_context(words[i]["text"])
            if text:
                groups.append([{**words[i], "text": text}])
            i += 1
            continue
        run = [words[i]]
        prev_trail = bounds[1]
        j = i + 1
        while j < n:
            if not all(ch in _LTR_INLINE_JOIN_CHARS for ch in prev_trail):
                break
            next_bounds = _ltr_word_boundaries(words[j]["text"])
            if next_bounds is not None and all(ch in _LTR_INLINE_JOIN_CHARS for ch in next_bounds[0]):
                run.append(words[j])
                prev_trail = next_bounds[1]
                j += 1
                continue
            if (
                _is_join_punct_token(words[j]["text"])
                and j + 1 < n
                and (after_bounds := _ltr_word_boundaries(words[j + 1]["text"])) is not None
                and all(ch in _LTR_INLINE_JOIN_CHARS for ch in after_bounds[0])
            ):
                run.append(words[j])
                run.append(words[j + 1])
                prev_trail = after_bounds[1]
                j += 2
                continue
            break
        if len(run) == 1:
            text = _reverse_visual_in_rtl_context(run[0]["text"])
            if text:
                groups.append([{**run[0], "text": text}])
        else:
            first_text = run[0]["text"]
            last_text = run[-1]["text"]
            first_runs = _iter_ltr_runs(first_text)
            last_runs = _iter_ltr_runs(last_text)
            lead = first_text[:first_runs[0][0]]
            trail = last_text[last_runs[-1][1]:]
            flipped_lead = trail[::-1].translate(_MIRROR_BRACKETS)
            flipped_trail = lead[::-1].translate(_MIRROR_BRACKETS)
            rebuilt = list(run)
            rebuilt[0] = {**run[0], "text": flipped_lead + first_text[first_runs[0][0]:]}
            rebuilt[-1] = {**run[-1], "text": last_text[:last_runs[-1][1]] + flipped_trail}
            groups.append(rebuilt)
        i = j
    reordered: list[dict[str, Any]] = []
    for group in reversed(groups):
        reordered.extend(group)
    return reordered


def _rapidocr(
    image: Image.Image,
    *,
    lang: str | None = None,
    cpu_threads: int | None = None,
) -> list[dict[str, Any]]:
    """The built-in engine: RapidOCR's detections on `image` as lines with word boxes normalized to the image."""
    img_w, img_h = float(image.width), float(image.height)
    if img_w <= 0.0 or img_h <= 0.0:
        return []
    canonical = normalize_rapidocr_lang(lang) if lang is not None else None
    is_rtl = canonical in _RTL_LANGS
    engine = _get_rapidocr(cpu_threads) if canonical is None else _get_rapidocr(cpu_threads, rec_lang=canonical)
    result = engine(image, return_word_box=True)
    boxes = getattr(result, "boxes", None)
    txts = getattr(result, "txts", None)
    if boxes is None or txts is None:
        return []
    raw_word_results = getattr(result, "word_results", None)
    word_lines = (
        raw_word_results
        if isinstance(raw_word_results, (list, tuple)) and len(raw_word_results) == len(boxes)
        else None
    )
    lines: list[dict[str, Any]] = []
    for idx, (poly, raw_text) in enumerate(zip(boxes, txts, strict=True)):
        raw_line = str(raw_text).strip()
        line_rtl = is_rtl and _has_rtl_chars(raw_line)
        line_text = _reverse_rtl_visual_text(raw_line) if line_rtl else raw_line
        box = _norm_poly(poly, img_w, img_h) if line_text else None
        if box is not None:
            line: dict[str, Any] = {"text": line_text, "x0": box[0], "y0": box[1], "x1": box[2], "y1": box[3]}
            if word_lines is not None:
                words = _extract_rapidocr_words(word_lines[idx], img_w, img_h)
                if words:
                    line["words"] = _reorder_rtl_words(words) if line_rtl else words
            lines.append(line)
    return lines


def register_ocr_engine(name: str, fn: Callable[..., Any], *, version: str | int = "1") -> None:
    """Register `fn(image, **opts) -> lines` as the OCR engine `name` for `ocr_pages(engine=name)`.

    `fn` gets one upright PIL image and returns a list of `{"text", "x0", "y0", "x1", "y1"}` dicts with boxes
    normalized to that image, or, for an engine with no geometry (such as a vision model), the page's text as a
    string or `{"text"}`-only lines; those pages are searchable and citable, with no highlight boxes. It receives `lang=` and `cpu_threads=` when it declares them and they are set.
    """
    _check_engine_signature(name, fn)
    _REGISTRY.register(name, fn, version=version)


def _check_engine_signature(name: str, fn: Any) -> None:
    try:
        params = list(inspect.signature(fn).parameters.values())
    except (TypeError, ValueError):
        return
    positional = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    takes_image = bool(params) and (
        params[0].kind in positional or params[0].kind is inspect.Parameter.VAR_POSITIONAL
    )
    required = [
        p.name for p in params[1:]
        if p.default is inspect.Parameter.empty
        and (p.kind in positional or p.kind is inspect.Parameter.KEYWORD_ONLY)
    ]
    if not takes_image or required:
        raise laceleaf.LaceleafError(
            "invalid_argument",
            f"OCR engine {name!r} must take (image, **opts) and return lines"
            + (f"; it also requires {', '.join(required)}" if required else ""),
        )


def unregister_ocr_engine(name: str) -> None:
    """Remove a previously registered OCR engine by name."""
    _REGISTRY.unregister(name)


def ocr_engines() -> tuple[str, ...]:
    """Names of the OCR engines registered in this process, sorted; any of them works as `engine=`."""
    return _REGISTRY.names()


def _engine_label(name: str, lang: str | None) -> str:
    """`name` or `name:lang`, the engine as `method` and `laceleaf_tools.ocr(engine=)` spell it."""
    return f"{name}:{lang}" if lang else name


def _ocr_method(name: str, lang: str | None) -> str:
    return f"ocr:{_engine_label(name, lang)}"


def _check_engine_lang(entry: EngineEntry, lang: str | None) -> None:
    if lang is None:
        return
    if not isinstance(lang, str) or not lang.strip():
        raise laceleaf.LaceleafError("invalid_argument", f"lang must be a non-empty string or None, not {lang!r}")
    if "lang" not in entry.options:
        raise laceleaf.LaceleafError(
            "invalid_argument",
            f"OCR engine {entry.name!r} does not accept lang={lang!r}; "
            f"omit lang= to use its default model or register an engine that accepts lang=",
        )
    if entry.name == "rapidocr":
        normalize_rapidocr_lang(lang)


def _check_engine_cpu_threads(entry: EngineEntry, cpu_threads: Any) -> int | None:
    checked = _check_cpu_threads(cpu_threads)
    if checked is not None and "cpu_threads" not in entry.options:
        raise laceleaf.LaceleafError(
            "invalid_argument",
            f"OCR engine {entry.name!r} does not accept cpu_threads={checked!r}",
        )
    return checked


def _check_auto_rotate(auto_rotate: Any, *, entry: EngineEntry | None = None) -> bool:
    if type(auto_rotate) is not bool:
        raise laceleaf.LaceleafError("invalid_argument", f"auto_rotate must be a bool, not {auto_rotate!r}")
    if auto_rotate and not _rapid_orientation_available() and (entry is None or entry.name == "rapidocr"):
        raise laceleaf.LaceleafError("missing_dependency", _orientation_hint())
    return auto_rotate


register_ocr_engine("rapidocr", _rapidocr, version="1")

_LITELLM_OCR_PROMPT = (
    "Transcribe every visible text line in this image exactly once, in natural reading order (keep that order "
    "across columns). Give each line its literal text and one tight axis-aligned box around it. The origin is the "
    "top-left, x increases right, and y increases down. The image is {width} by {height} pixels. {boxes} "
    'Reply with JSON only: {{"lines": [{{"text": ..., "{field}": [...]}}, ...]}}, with an empty lines list only '
    "when the image has no text. No commentary, no markdown."
)
_OUTER_FENCE = re.compile(r"```[^\n]*\n(.*?)\n?```", re.DOTALL)


def _strip_outer_fence(text: str) -> str:
    stripped = text.strip()
    fenced = _OUTER_FENCE.fullmatch(stripped)
    return fenced.group(1).strip() if fenced else stripped


def _png_data_uri(image: Image.Image, size: tuple[int, int]) -> str:
    img = image if image.mode in ("RGB", "L", "RGBA") else image.convert("RGB")
    if img.size != size:
        img = img.resize(size, Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return f"data:image/png;base64,{base64.b64encode(buf.getvalue()).decode('ascii')}"


def _positioned_lines_schema(dialect: BoxDialect, *, closed: bool) -> dict[str, Any]:
    """`{"lines": [{"text", <dialect.field>}]}`; `closed` adds `additionalProperties: false`, which OpenAI- and
    Anthropic-style structured output want and Gemini's response schema does not take."""
    item: dict[str, Any] = {
        "type": "object",
        "properties": {"text": {"type": "string"}, dialect.field: {"type": "array", "items": {"type": "number"}}},
        "required": ["text", dialect.field],
    }
    schema: dict[str, Any] = {
        "type": "object", "properties": {"lines": {"type": "array", "items": item}}, "required": ["lines"],
    }
    if closed:
        item["additionalProperties"] = False
        schema["additionalProperties"] = False
    return schema


def _positioned_response_format(litellm: Any, model: str, dialect: BoxDialect) -> dict[str, Any] | None:
    """Gemini (native or Vertex) takes LiteLLM's `json_object` + `response_schema`; other models that LiteLLM says
    support a response schema get the generic `json_schema` form; the rest rely on the JSON the prompt asks for."""
    if model.strip().lower().split("/", 1)[0] in ("gemini", "vertex_ai") and dialect is GEMINI_BOXES:
        return {"type": "json_object", "response_schema": _positioned_lines_schema(dialect, closed=False)}
    try:
        supported = bool(litellm.supports_response_schema(model))
    except Exception:
        supported = False
    if not supported:
        return None
    return {
        "type": "json_schema",
        "json_schema": {"name": "ocr_lines", "schema": _positioned_lines_schema(dialect, closed=True)},
    }


def _decode_positioned_lines(
    content: str, dialect: BoxDialect, *, width: int, height: int,
) -> str | list[dict[str, Any]]:
    """A model reply as OCR engine lines: boxed lines when every line has a valid box in `dialect`; `{'text'}`
    lines, in order, when any box is missing or bad or a line is a bare string; the reply itself as plain text
    when it is not the JSON asked for. A line that is neither text nor an object with text fails the page."""
    text = _strip_outer_fence(content)
    try:
        data = json.loads(text)
    except ValueError:
        return text
    raw_lines = data.get("lines") if isinstance(data, dict) else data
    if not isinstance(raw_lines, list):
        return text
    lines: list[dict[str, Any]] = []
    boxed = True
    for index, item in enumerate(raw_lines):
        if isinstance(item, str):
            if item.strip():
                lines.append({"text": item.strip()})
                boxed = False
            continue
        if not isinstance(item, Mapping):
            raise laceleaf.LaceleafError("invalid_result", f"OCR line {index} is neither text nor an object: {item!r:.80}")
        line_text = item.get("text") if isinstance(item.get("text"), str) else item.get("label")
        if not isinstance(line_text, str):
            raise laceleaf.LaceleafError("invalid_result", f"OCR line {index} has no text or label: {dict(item)!r:.120}")
        if not line_text.strip():
            continue
        line: dict[str, Any] = {"text": line_text.strip()}
        box = decode_box(dialect, item.get(dialect.field), width=width, height=height)
        rounded = tuple(round(v, 5) for v in box) if box is not None else None
        if rounded is None or not (rounded[0] < rounded[2] and rounded[1] < rounded[3]):
            boxed = False
        else:
            line.update(zip(("x0", "y0", "x1", "y1"), rounded, strict=True))
        lines.append(line)
    if boxed:
        return lines
    return [{"text": line["text"]} for line in lines]


def _litellm_ocr_engine(model: str) -> Callable[[Image.Image], str | list[dict[str, Any]]]:
    """The `"litellm:<model>"` engine: it sends the upright image to a LiteLLM vision `model` and asks for each line
    with a box in the model family's declared coordinate dialect. Lines come back boxed when every box decodes, as
    text-only lines when any does not. Provider keys and endpoints come from LiteLLM's usual environment variables."""
    label = f"{LITELLM_ENGINE_PREFIX}{model}"
    litellm = import_optional(
        "litellm", f"OCR engine {label!r} needs litellm. Install it with python -m pip install 'laceleaf[llm]'.",
    )
    if not model.strip():
        raise laceleaf.LaceleafError("invalid_argument", f"OCR engine {label!r} needs a model, e.g. 'litellm:gemini/gemini-2.5-flash'")
    try:
        litellm.get_llm_provider(model)
    except Exception as exc:
        raise laceleaf.LaceleafError(
            "invalid_argument", f"OCR engine {label!r}: LiteLLM does not know the provider of {model!r} ({exc})",
        ) from None
    dialect = box_dialect(model)
    response_format = _positioned_response_format(litellm, model, dialect)
    max_tokens = model_max_tokens(litellm, model)

    def litellm_ocr(image: Image.Image) -> str | list[dict[str, Any]]:
        offline_mod.check_litellm_offline(model, None, op=f"ocr_pages(engine={label!r})")
        width, height = send_size(dialect, image.width, image.height)
        prompt = _LITELLM_OCR_PROMPT.format(
            width=width, height=height, boxes=box_instruction(dialect), field=dialect.field,
        )
        image_url: dict[str, Any] = {"url": _png_data_uri(image, (width, height))}
        if dialect.detail:
            image_url["detail"] = dialect.detail
        content = [{"type": "text", "text": prompt}, {"type": "image_url", "image_url": image_url}]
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
            raise laceleaf.LaceleafError("tool_error", f"OCR engine {label!r} failed: {exc}") from None
        return _decode_positioned_lines(completion_text(response, f"OCR engine {label!r}", subject="page"), dialect, width=width, height=height)

    return litellm_ocr


def _validate_box_item(item: Any, engine_name: str, kind: str) -> dict[str, Any]:
    if not isinstance(item, Mapping) or not isinstance(item.get("text"), str):
        raise laceleaf.LaceleafError(
            "invalid_result",
            f"OCR engine {engine_name!r} {kind} must be a dict with 'text', 'x0', 'y0', 'x1' and 'y1'",
        )
    coords: list[float] = []
    for key in ("x0", "y0", "x1", "y1"):
        val = item.get(key)
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise laceleaf.LaceleafError(
                "invalid_result",
                f"OCR engine {engine_name!r} {kind} {item['text']!r} has non-numeric {key}={val!r}",
            )
        coords.append(float(val))
    try:
        box = laceleaf.Box(coords[0], coords[1], coords[2], coords[3])
    except laceleaf.LaceleafError as e:
        raise laceleaf.LaceleafError("invalid_result", f"OCR engine {engine_name!r} returned an invalid box: {e}") from None
    return {"text": item["text"], "x0": box.x0, "y0": box.y0, "x1": box.x1, "y1": box.y1}


_BOX_KEYS = ("x0", "y0", "x1", "y1")


def _has_box(line: Mapping[str, Any]) -> bool:
    """Whether a validated line carries a box; lines from an engine without geometry are `{'text'}` only."""
    return "x0" in line


def _validate_lines(raw_lines: Any, engine_name: str) -> list[dict[str, Any]]:
    """Validate an engine's result into typed `{'text', 'x0', 'y0', 'x1', 'y1'}` dicts with optional `'words'`, or,
    for an engine without geometry (a string, or lines with only `'text'`), into `{'text'}` dicts."""
    if isinstance(raw_lines, str):
        return [{"text": text} for text in raw_lines.strip().splitlines()] if raw_lines.strip() else []
    if not isinstance(raw_lines, (list, tuple)):
        raise laceleaf.LaceleafError(
            "invalid_result",
            f"OCR engine {engine_name!r} must return a list of lines or a string, not {type(raw_lines).__name__}",
        )
    boxed = [isinstance(item, Mapping) and any(k in item for k in _BOX_KEYS) for item in raw_lines]
    if not any(boxed):
        out_text: list[dict[str, Any]] = []
        for item in raw_lines:
            if not isinstance(item, Mapping) or not isinstance(item.get("text"), str) or "words" in item:
                raise laceleaf.LaceleafError(
                    "invalid_result",
                    f"OCR engine {engine_name!r} line must be a dict with 'text' and either a box "
                    f"('x0', 'y0', 'x1', 'y1', optional 'words') or nothing else, not {item!r}",
                )
            out_text.append({"text": item["text"]})
        return out_text
    if not all(boxed):
        raise laceleaf.LaceleafError(
            "invalid_result",
            f"OCR engine {engine_name!r} returned some lines with boxes and some without; "
            "return boxes on every line, or text only (a string or {'text'} lines) when the engine has no geometry",
        )
    out: list[dict[str, Any]] = []
    for item in raw_lines:
        line = _validate_box_item(item, engine_name, "line")
        if "words" in item:
            raw_words = item["words"]
            if not isinstance(raw_words, (list, tuple)):
                raise laceleaf.LaceleafError(
                    "invalid_result",
                    f"OCR engine {engine_name!r} line 'words' must be a list of word boxes, not {type(raw_words).__name__}",
                )
            words = [_validate_box_item(word, engine_name, "word") for word in raw_words]
            if words:
                line["words"] = words
        out.append(line)
    return out


def _unrotate_box(item: Mapping[str, Any], rot: int) -> dict[str, Any]:
    x0, y0, x1, y1 = item["x0"], item["y0"], item["x1"], item["y1"]
    if rot == 90:
        x0, y0, x1, y1 = 1.0 - y1, x0, 1.0 - y0, x1
    elif rot == 180:
        x0, y0, x1, y1 = 1.0 - x1, 1.0 - y1, 1.0 - x0, 1.0 - y0
    elif rot == 270:
        x0, y0, x1, y1 = y0, 1.0 - x1, y1, 1.0 - x0
    return {"text": item["text"], "x0": round(x0, 5), "y0": round(y0, 5), "x1": round(x1, 5), "y1": round(y1, 5)}


def _unrotate_line(line: dict[str, Any], rot: int) -> dict[str, Any]:
    """Map a line box (and any attached word boxes) found on the image turned `rot` degrees CCW back onto the unturned image."""
    if not _has_box(line):
        return line
    out = _unrotate_box(line, rot)
    words = line.get("words")
    if words:
        out["words"] = [_unrotate_box(word, rot) for word in words]
    return out


# A word gap wider than this many median character widths gets a space when the line string has none.
# Checked on 57 hand-labelled boundaries over 47 scanned pages (#11256): every wanted space, 5 unwanted.
_WORD_GAP_SPACE_RATIO = 0.6


def _space_by_word_gaps(line: dict[str, Any], img_w: int, img_h: int) -> dict[str, Any]:
    """Insert one space where the engine split two words but ran them together in the line text, if their
    boxes are farther apart than `_WORD_GAP_SPACE_RATIO` median character widths. Measured on the image the
    engine read, so a sideways scan read upright gets the same text. No space goes next to a one-character
    word: on noisy or wide-tracked scans those are usually letters broken out of a word (`SH|I|PING`). The line
    is kept as is when its words do not line up with its text, when it is vertical, or when it holds
    right-to-left script."""
    words = line.get("words")
    text = line["text"]
    if not words or len(words) < 2 or any(not w["text"].strip() for w in words):
        return line
    if (line["y1"] - line["y0"]) * img_h > 1.2 * (line["x1"] - line["x0"]) * img_w:
        return line
    if any(unicodedata.bidirectional(ch) in ("R", "AL", "AN") for ch in text):
        return line
    pos = 0
    joins: list[int] = []
    for i, word in enumerate(words):
        at = text.find(word["text"], pos)
        if at < 0 or text[pos:at].strip():
            return line
        if i and at == pos and len(word["text"]) > 1 and len(words[i - 1]["text"]) > 1:
            joins.append(i)
        pos = at + len(word["text"])
    if text[pos:].strip() or not joins:
        return line
    widths = [(w["x1"] - w["x0"]) / len(w["text"]) for w in words if len(w["text"]) >= 2]
    char_w = statistics.median(widths) if widths else (line["x1"] - line["x0"]) / len(text)
    pos, out = 0, []
    for i, word in enumerate(words):
        at = text.find(word["text"], pos)
        if i in joins and word["x0"] - words[i - 1]["x1"] > _WORD_GAP_SPACE_RATIO * char_w:
            out.append(" ")
        out.append(text[pos:at + len(word["text"])])
        pos = at + len(word["text"])
    spaced = "".join(out) + text[pos:]
    return line if spaced == text else {**line, "text": spaced}


EngineRun = Callable[[Image.Image, int], list[dict[str, Any]]]


def _engine_runner(
    entry: EngineEntry,
    *,
    lang: str | None,
    cpu_threads: int | None,
    auto_rotate: bool = False,
) -> EngineRun:
    """`run(image, rot)`: call the engine on `image` turned `rot` degrees CCW; boxes come back on `image`."""
    kwargs: dict[str, Any] = {}
    if lang is not None:
        kwargs["lang"] = lang
    if cpu_threads is not None:
        kwargs["cpu_threads"] = cpu_threads
    if "auto_rotate" in entry.options:
        kwargs["auto_rotate"] = auto_rotate

    def run(image: Image.Image, rot: int) -> list[dict[str, Any]]:
        transpose = _orientation_transpose(rot)
        turned = image if transpose is None else image.transpose(transpose)
        lines = [_space_by_word_gaps(ln, turned.width, turned.height)
                 for ln in _validate_lines(entry.fn(turned, **kwargs), entry.name)]
        return [_unrotate_line(ln, rot) for ln in lines] if transpose is not None else lines

    return run


def _read_image_with_rotation(
    run: EngineRun, image: Image.Image, *, auto_rotate: bool, cpu_threads: int | None,
) -> tuple[list[dict[str, Any]], int]:
    """OCR `image`, turned upright first when `auto_rotate`; return `(lines, detected_rotation)`."""
    rot = _detect_orientation(image, cpu_threads) if auto_rotate else 0
    return run(image, rot), rot


def _read_image(run: EngineRun, image: Image.Image, *, auto_rotate: bool, cpu_threads: int | None) -> list[dict[str, Any]]:
    """OCR `image`, turned upright first when `auto_rotate`; line boxes are normalized to `image`."""
    return _read_image_with_rotation(run, image, auto_rotate=auto_rotate, cpu_threads=cpu_threads)[0]


def _orientation_key(
    lines: Sequence[Mapping[str, Any]], width: int, height: int, *, turned: bool = False,
) -> tuple[int, int, int]:
    """`(horizontal lines, vertical lines, characters)` of lines on a `width` x `height` image, counted as read on
    that image turned a quarter turn when `turned`."""
    horiz = vert = chars = 0
    for ln in lines:
        text = str(ln["text"]).strip()
        if not text:
            continue
        if not _has_box(ln):
            horiz += 1
            chars += len(text)
            continue
        w, h = (ln["x1"] - ln["x0"]) * width, (ln["y1"] - ln["y0"]) * height
        if turned:
            w, h = h, w
        if h > w * 1.2:
            vert += 1
        else:
            horiz += 1
        chars += len(text)
    return horiz, vert, chars


def _read_embedded_image(
    run: EngineRun,
    crop: Image.Image,
    *,
    auto_rotate: bool,
    external_rotate: bool | None = None,
    cpu_threads: int | None,
) -> list[dict[str, Any]]:
    """OCR one embedded image; without `auto_rotate`, mostly-vertical text is also read turned 90 and 270 degrees
    and the reading with the most horizontal lines, then characters, wins."""
    if auto_rotate:
        use_ext = auto_rotate if external_rotate is None else external_rotate
        return _read_image(run, crop, auto_rotate=use_ext, cpu_threads=cpu_threads)
    best = run(crop, 0)
    horiz, vert, chars = _orientation_key(best, crop.width, crop.height)
    if vert > horiz:
        best_key = (horiz, chars)
        for rot in (90, 270):
            lines = run(crop, rot)
            c_horiz, _c_vert, c_chars = _orientation_key(lines, crop.width, crop.height, turned=True)
            if (c_horiz, c_chars) > best_key:
                best, best_key = lines, (c_horiz, c_chars)
    return best


def _union_box(lines: Sequence[Mapping[str, Any]]) -> list[float] | None:
    lines = [ln for ln in lines if _has_box(ln)]
    if not lines:
        return None
    return [
        min(ln["x0"] for ln in lines),
        min(ln["y0"] for ln in lines),
        max(ln["x1"] for ln in lines),
        max(ln["y1"] for ln in lines),
    ]


def _check_images(images: Any) -> bool:
    if not isinstance(images, bool):
        raise laceleaf.LaceleafError("invalid_argument", f"images must be a bool, not {images!r}")
    return images


def _seed_page_text(page: laceleaf.Page, text: str) -> None:
    """Cache the embedded text the OCR gate read, so `page.cite()` does not open PDFium again."""
    blob_fact(page.path, page.number, "text", lambda: text)


def _page_bbox_cite(
    page: laceleaf.Page,
    bbox: Sequence[float],
    page_size: tuple[float, float] | None,
) -> laceleaf.Citation:
    if page_size is not None and isinstance(bbox, (tuple, list)) and len(bbox) == 4:
        msg = "bbox coordinates must be finite real numbers in [0, 1]"
        x0, y0, x1, y1 = (_parse_finite_float(v, msg) for v in bbox)
        return page.cite(
            location=laceleaf.Box(
                x0, y0, x1, y1,
                page=page.number,
                width=float(page_size[0]),
                height=float(page_size[1]),
            )
        )
    return page.cite(bbox=bbox)


def _finalize_embedded_text_lines(
    text: str,
    line_boxes: Sequence[Rect | None],
    *,
    fallback_box: Rect,
) -> list[dict[str, Any]]:
    parts = text.split("\n")
    last_box = next((b for b in line_boxes if b is not None), fallback_box)
    out: list[dict[str, Any]] = []
    for line, box in zip(parts, line_boxes, strict=True):
        use = box if box is not None else last_box
        last_box = use
        out.append({"text": line, "x0": use[0], "y0": use[1], "x1": use[2], "y1": use[3]})
    return out


def _norm_dedup_text(text: str) -> str:
    return " ".join(text.split()).casefold()


def _boxes_overlap(a: Mapping[str, Any], b: Mapping[str, Any], *, min_ratio: float = 0.35) -> bool:
    min_w = min(float(a["x1"]) - float(a["x0"]), float(b["x1"]) - float(b["x0"]))
    min_h = min(float(a["y1"]) - float(a["y0"]), float(b["y1"]) - float(b["y0"]))
    if min_w <= 0.0 or min_h <= 0.0:
        return False
    ix = max(0.0, min(float(a["x1"]), float(b["x1"])) - max(float(a["x0"]), float(b["x0"])))
    iy = max(0.0, min(float(a["y1"]), float(b["y1"])) - max(float(a["y0"]), float(b["y0"])))
    return (ix / min_w) >= min_ratio and (iy / min_h) >= min_ratio


def _is_native_duplicate(
    ocr_line: Mapping[str, Any],
    embedded_lines: Sequence[Mapping[str, Any]],
) -> bool:
    norm = _norm_dedup_text(str(ocr_line["text"]))
    return bool(norm) and any(
        _norm_dedup_text(str(emb["text"])) == norm and (not _has_box(ocr_line) or _boxes_overlap(ocr_line, emb))
        for emb in embedded_lines
    )


def _crop_box_to_page(
    item: Mapping[str, Any],
    crop: tuple[int, int, int, int],
    size: tuple[int, int],
) -> dict[str, Any] | None:
    px0, py0, px1, py1 = crop
    img_w, img_h = size
    cw, ch = px1 - px0, py1 - py0
    x0 = round(max(0.0, min(1.0, (px0 + item["x0"] * cw) / img_w)), 5)
    y0 = round(max(0.0, min(1.0, (py0 + item["y0"] * ch) / img_h)), 5)
    x1 = round(max(0.0, min(1.0, (px0 + item["x1"] * cw) / img_w)), 5)
    y1 = round(max(0.0, min(1.0, (py0 + item["y1"] * ch) / img_h)), 5)
    if x0 < x1 and y0 < y1:
        return {"text": item["text"], "x0": x0, "y0": y0, "x1": x1, "y1": y1}
    return None


def _crop_lines_to_page(
    lines: Sequence[Mapping[str, Any]],
    crop: tuple[int, int, int, int],
    size: tuple[int, int],
) -> list[dict[str, Any]]:
    """Map lines (and any attached word boxes) normalized to the pixel `crop` of a `size` image onto the whole image, dropping degenerate boxes."""
    out: list[dict[str, Any]] = []
    for ln in lines:
        if not _has_box(ln):
            out.append({"text": ln["text"]})
            continue
        mapped = _crop_box_to_page(ln, crop, size)
        if mapped is None:
            continue
        raw_words = ln.get("words")
        if raw_words:
            mapped_words = [
                mw for word in raw_words if (mw := _crop_box_to_page(word, crop, size)) is not None
            ]
            if mapped_words:
                mapped["words"] = mapped_words
        out.append(mapped)
    return out


def _split_lines_and_words(
    lines: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Strip internal `'words'` from each line dict and return `(lines, flat_words)` in reading order; both are
    empty when any line has no box, so a page read without geometry stores none."""
    if not all(_has_box(ln) for ln in lines):
        return [], []
    clean_lines: list[dict[str, Any]] = []
    flat_words: list[dict[str, Any]] = []
    for ln in lines:
        clean_lines.append({"text": ln["text"], "x0": ln["x0"], "y0": ln["y0"], "x1": ln["x1"], "y1": ln["y1"]})
        words = ln.get("words")
        if words:
            for word in words:
                flat_words.append(
                    {"text": word["text"], "x0": word["x0"], "y0": word["y0"], "x1": word["x1"], "y1": word["y1"]}
                )
    return clean_lines, flat_words


def _ocr_embedded_images(
    page: laceleaf.Page,
    engine_name: str,
    run: EngineRun,
    prep: PageOcrPrep,
    *,
    auto_rotate: bool,
    external_rotate: bool | None = None,
    cpu_threads: int | None,
) -> dict[str, Any] | None:
    """OCR the qualifying images on a page whose embedded text passed the gate, appending text not already embedded."""
    rendered = prep.image
    if rendered is None or not prep.regions:
        return None
    rw, rh = rendered.size
    image_lines: list[dict[str, Any]] = []
    for rx0, ry0, rx1, ry1 in prep.regions:
        px0 = max(0, min(rw - 1, int(math.floor(rx0 * rw))))
        py0 = max(0, min(rh - 1, int(math.floor(ry0 * rh))))
        px1 = max(px0 + 1, min(rw, int(math.ceil(rx1 * rw))))
        py1 = max(py0 + 1, min(rh, int(math.ceil(ry1 * rh))))
        crop = (px0, py0, px1, py1)
        local = _read_embedded_image(
            run,
            rendered.crop(crop),
            auto_rotate=auto_rotate,
            external_rotate=external_rotate,
            cpu_threads=cpu_threads,
        )
        image_lines.extend(ln for ln in _crop_lines_to_page(local, crop, (rw, rh)) if ln["text"].strip())
    if not image_lines:
        return None
    method = f"embedded+ocr:{engine_name}"
    # Box-less image text cannot be located on the page; cite the whole page, not the native text layer.
    cite = page.cite() if all(_has_box(ln) for ln in image_lines) else page.cite(location=laceleaf.WholeFile())
    decision_text = prep.decision.text
    if not decision_text:
        image_text = "\n".join(item["text"] for item in image_lines)
        clean_lines, words = _split_lines_and_words(image_lines)
        return {
            "key": "page",
            "text": image_text,
            "method": method,
            "lines": clean_lines,
            "words": words,
            "rotation": 0,
            "cite": cite,
        }
    first_img_box = next(
        ((ln["x0"], ln["y0"], ln["x1"], ln["y1"]) for ln in image_lines if _has_box(ln)), (0.0, 0.0, 1.0, 1.0),
    )
    embedded_lines = _finalize_embedded_text_lines(
        decision_text,
        prep.embedded_line_boxes or [None] * len(decision_text.split("\n")),
        fallback_box=first_img_box,
    )
    image_lines = [ln for ln in image_lines if not _is_native_duplicate(ln, embedded_lines)]
    if not image_lines:
        return None
    image_text = "\n".join(item["text"] for item in image_lines)
    last = embedded_lines[-1]
    sep_line = {"text": "", "x0": last["x0"], "y0": last["y0"], "x1": last["x1"], "y1": last["y1"]}
    clean_lines, words = _split_lines_and_words([*embedded_lines, sep_line, *image_lines])
    return {
        "key": "page",
        "text": f"{decision_text}\n\n{image_text}",
        "method": method,
        "lines": clean_lines,
        "words": words,
        "rotation": 0,
        "cite": cite,
    }


def _region_ocr_gate(region: laceleaf.Region, *, min_chars: int) -> OcrGateDecision:
    assert region.page is not None
    path = ensure(region.path)
    page_num = region.page
    decision = blob_fact(
        path,
        page_num,
        f"ocr_gate:{min_chars}",
        lambda: pdf_page_ocr_gate(path, page_num, min_chars=min_chars),
    )
    blob_fact(path, page_num, "text", lambda: decision.text)
    return decision


def _ocr_single_region(
    region: laceleaf.Region,
    *,
    engine_name: str,
    run: EngineRun,
    dpi: int,
    min_chars: int,
    force: bool,
    auto_rotate: bool,
    cpu_threads: int | None,
) -> dict[str, Any]:
    if not force and region.page is not None:
        decision = _region_ocr_gate(region, min_chars=min_chars)
        if not decision.needs_ocr:
            embedded = region.text()
            if len(embedded.strip()) >= min_chars:
                words = extract_region_embedded_words(region.path, region.page, region.box)
                return {
                    "key": "page",
                    "text": embedded,
                    "method": "embedded",
                    "lines": [],
                    "words": words,
                    "rotation": 0,
                    "cite": region.cite(),
                }
    local, rot = _read_image_with_rotation(
        run, region.image(dpi=dpi), auto_rotate=auto_rotate, cpu_threads=cpu_threads,
    )
    page_lines: list[dict[str, Any]] = []
    page_words: list[dict[str, Any]] = []
    for ln in local if all(_has_box(ln) for ln in local) else ():
        mapped = remap_crop_rect_to_page(region.box, (ln["x0"], ln["y0"], ln["x1"], ln["y1"]))
        if mapped is not None:
            page_lines.append({"text": ln["text"], "x0": mapped[0], "y0": mapped[1], "x1": mapped[2], "y1": mapped[3]})
            for word in ln.get("words") or ():
                mapped_word = remap_crop_rect_to_page(region.box, (word["x0"], word["y0"], word["x1"], word["y1"]))
                if mapped_word is not None:
                    page_words.append(
                        {
                            "text": word["text"],
                            "x0": mapped_word[0],
                            "y0": mapped_word[1],
                            "x1": mapped_word[2],
                            "y1": mapped_word[3],
                        }
                    )
    local_bbox = _union_box(local)
    cite = region.cite(bbox=local_bbox) if local_bbox is not None else region.cite()
    text = "\n".join(ln["text"] for ln in local)
    return {
        "key": "page",
        "text": text,
        "method": f"ocr:{engine_name}",
        "lines": page_lines,
        "words": page_words,
        "rotation": rot,
        "cite": cite,
    }


def _is_image_file(unit: Any) -> bool:
    return (
        isinstance(unit, laceleaf.File)
        and unit.page_count is None
        and (unit.kind == "image" or Path(unit.path).suffix.lower() in IMAGE_SUFFIXES)
    )


def _ocr_single_image_file(
    unit: laceleaf.File,
    *,
    engine_name: str,
    lang: str | None,
    run: EngineRun,
    auto_rotate: bool,
    cpu_threads: int | None,
) -> dict[str, Any]:
    image = unit.image()
    lines, rot = _read_image_with_rotation(
        run, image, auto_rotate=auto_rotate, cpu_threads=cpu_threads,
    )
    bbox = _union_box(lines)
    cite = unit.cite(bbox=bbox) if bbox is not None else unit.cite()
    clean_lines, words = _split_lines_and_words(lines)
    return {
        "key": "page",
        "text": "\n".join(ln["text"] for ln in lines),
        "method": _ocr_method(engine_name, lang),
        "lines": clean_lines,
        "words": words,
        "rotation": rot,
        "cite": cite,
    }


@laceleaf.tool(
    columns={"text": str, "method": str, "lines": LINES_COLUMN_TYPE, "words": LINES_COLUMN_TYPE, "rotation": int},
    name="ocr_pages",
    tag=_REGISTRY.version_tag_fn(_OCR_TOOL_VERSION, default="rapidocr"),
    paid=lambda settings: _ocr_engine_is_hosted(settings.get("engine", "rapidocr")),
)
def _ocr_pages_tool(  # noqa: PLR0913
    page: laceleaf.Page | laceleaf.Region | laceleaf.File,
    *,
    engine: str | OcrEngineRef = "rapidocr",
    lang: str | None = None,
    dpi: int = 200,
    min_chars: int = 1,
    force: bool = False,
    cpu_threads: int | None = None,
    images: bool = False,
    auto_rotate: bool = False,
) -> dict[str, Any]:
    is_img_file = _is_image_file(page)
    if not isinstance(page, (laceleaf.Page, laceleaf.Region)) and not is_img_file:
        raise laceleaf.LaceleafError(
            "invalid_argument",
            "ocr_pages must be run over PDF pages, regions, or image files "
            "(use b.pages(...), b.regions(...), or an image file collection)",
        )
    use_images = _check_images(images)
    entry = _REGISTRY.get(engine)
    if cpu_threads is None and isinstance(engine, OcrEngineRef):
        cpu_threads = engine.cpu_threads
    _check_engine_lang(entry, lang)
    checked_threads = _check_engine_cpu_threads(entry, cpu_threads)
    use_auto_rotate = _check_auto_rotate(auto_rotate, entry=entry)
    use_external_rotate = use_auto_rotate and _rapid_orientation_available()
    run = _engine_runner(
        entry,
        lang=lang,
        cpu_threads=checked_threads,
        auto_rotate=use_auto_rotate and not use_external_rotate,
    )
    if is_img_file:
        assert isinstance(page, laceleaf.File)
        return _ocr_single_image_file(
            page,
            engine_name=entry.name,
            lang=lang,
            run=run,
            auto_rotate=use_external_rotate,
            cpu_threads=checked_threads,
        )
    if isinstance(page, laceleaf.Region):
        return _ocr_single_region(
            page,
            engine_name=_engine_label(entry.name, lang),
            run=run,
            dpi=dpi,
            min_chars=min_chars,
            force=force,
            auto_rotate=use_external_rotate,
            cpu_threads=checked_threads,
        )
    assert isinstance(page, laceleaf.Page)
    prep = inspect_page_for_ocr(
        page.path, page.number, dpi=dpi, min_chars=min_chars, force=force, include_regions=use_images,
    )
    _seed_page_text(page, prep.decision.text)
    if prep.page_size is not None:
        blob_fact(page.path, page.number, "size", lambda: prep.page_size)
    if not prep.decision.needs_ocr:
        if use_images:
            combined = _ocr_embedded_images(
                page,
                _engine_label(entry.name, lang),
                run,
                prep,
                auto_rotate=use_auto_rotate,
                external_rotate=use_external_rotate,
                cpu_threads=checked_threads,
            )
            if combined is not None:
                return combined
        return {
            "key": "page",
            "text": prep.decision.text,
            "method": "embedded",
            "lines": [],
            "words": prep.embedded_words or [],
            "rotation": 0,
            "cite": page.cite(),
        }
    assert prep.image is not None
    lines, rot = _read_image_with_rotation(
        run, prep.image, auto_rotate=use_external_rotate, cpu_threads=checked_threads,
    )
    bbox = _union_box(lines)
    cite = (
        _page_bbox_cite(page, bbox, prep.page_size) if bbox is not None else page.cite(location=laceleaf.WholeFile())
    )
    clean_lines, words = _split_lines_and_words(lines)
    return {
        "key": "page",
        "text": "\n".join(ln["text"] for ln in lines),
        "method": _ocr_method(entry.name, lang),
        "lines": clean_lines,
        "words": words,
        "rotation": rot,
        "cite": cite,
    }


def _configure_ocr_pages(bound: dict[str, Any]) -> ConfiguredTool:
    _check_images(bound.get("images", False))
    entry, ref = _REGISTRY.bind(bound.get("engine", "rapidocr"))
    cpu_threads = bound.pop("cpu_threads", None)
    if cpu_threads is None and isinstance(ref, OcrEngineRef):
        cpu_threads = ref.cpu_threads
    _check_engine_lang(entry, bound.get("lang"))
    checked_threads = _check_engine_cpu_threads(entry, cpu_threads)
    _check_auto_rotate(bound.get("auto_rotate", False), entry=entry)
    bound["engine"] = replace(ref, cpu_threads=checked_threads) if checked_threads is not None else ref
    return ConfiguredTool(fn=_ocr_pages_tool.fn, settings=bound)


ocr_pages = wrap_bound_tool(
    _ocr_pages_tool,
    _configure_ocr_pages,
    name="ocr_pages",
    doc=(
        "Configure or run page/image OCR (default engine: `rapidocr`); binds engine identity into Laceleaf's recipe fingerprint.\n\n"
        "Runs over PDF pages (`b.pages(...)`), regions (`b.regions(...)`), or standalone image files (`kind == 'image'`, "
        "including PNG/JPG collections and `video_frames` outputs). "
        "The default `rapidocr` engine uses its Chinese/Japanese/English/Latin model when `lang=None`, and selects "
        "language-specific RapidOCR recognition models when `lang=` is set: `'arabic'` (`'ar'`, `'fa'`), `'ch'` (`'zh'`), "
        "`'chinese_cht'` (`'zh-tw'`), `'cyrillic'` (`'ru'`, `'uk'`, `'bg'`, `'sr'`, `'be'`, `'kk'`), `'eslav'`, "
        "`'devanagari'` (`'hi'`, `'mr'`, `'ne'`, `'sa'`), `'el'` (`'greek'`), `'en'`, `'latin'` (`'fr'`, `'de'`, `'es'`, "
        "`'pt'`, `'it'`, `'nl'`, `'pl'`, `'tr'`, `'vi'`, `'id'`), `'japan'` (`'ja'`), `'ka'` (`'kn'`), `'korean'` "
        "(`'ko'`), `'ta'`, `'te'`, and `'th'`. Arabic/Persian OCR lines are reordered from visual to logical RTL.\n"
        "Pass `cpu_threads=` (or set `ORT_NUM_THREADS`) to cap ONNX Runtime threads without invalidating cached OCR.\n"
        "Pass `images=True` to also OCR qualifying embedded raster images on text-bearing PDF pages "
        "(images covering at least 1.5% of the visible page area with width and height at least 36 pt), "
        "appending extracted image text with full-page normalized line boxes.\n"
        "Pass `auto_rotate=True` to detect 0/90/180/270 orientation via `rapid-orientation`, rotate upright before OCR, "
        "and map line boxes back into original page coordinates.\n"
        "Custom engines registered with `register_ocr_engine` get `lang` and `cpu_threads` when they declare them.\n"
        "`engine=\"litellm:<model>\"` (such as `\"litellm:gemini/gemini-2.5-flash\"`) reads each page with a LiteLLM "
        "vision model, using the provider's usual environment variables, and returns line boxes in the coordinate "
        "dialect declared for the model family (text-only lines when a page's boxes do not decode)."
    ),
)


def _check_min_chars(min_chars: Any) -> int:
    if isinstance(min_chars, bool) or not isinstance(min_chars, int) or min_chars < 0:
        raise laceleaf.LaceleafError("invalid_argument", "min_chars must be a non-negative integer")
    return min_chars


def _page_text_tag(_settings: dict[str, Any]) -> str:
    return _PAGE_TEXT_TOOL_VERSION


@laceleaf.tool(
    columns={
        "text": str,
        "has_text": bool,
        "needs_ocr": bool,
        "reason": str,
        "char_count": int,
        "garbled": bool,
        "garbled_score": float,
        "words": LINES_COLUMN_TYPE,
    },
    name="page_text",
    tag=_page_text_tag,
)
def _page_text_tool(page: laceleaf.Page | laceleaf.File, *, min_chars: int = 1) -> dict[str, Any]:
    checked = _check_min_chars(min_chars)
    if _is_image_file(page):
        assert isinstance(page, laceleaf.File)
        return {
            "key": "page",
            "text": "",
            "has_text": False,
            "needs_ocr": True,
            "reason": "image",
            "char_count": 0,
            "garbled": False,
            "garbled_score": None,
            "words": [],
            "cite": page.cite(),
        }
    if not isinstance(page, laceleaf.Page):
        raise laceleaf.LaceleafError(
            "invalid_argument",
            "page_text must be run over PDF pages or image files (use b.pages(collection) for PDFs)",
        )
    decision, words = inspect_page_for_text(page.path, page.number, min_chars=checked)
    return {
        "key": "page",
        "text": "" if decision.needs_ocr else decision.text,
        "has_text": not decision.needs_ocr,
        "needs_ocr": decision.needs_ocr,
        "reason": decision.reason,
        "char_count": decision.char_count,
        "garbled": is_garbled(decision.garbled_score),
        "garbled_score": decision.garbled_score,
        "words": words,
        "cite": page.cite(),
    }


def _configure_page_text(bound: dict[str, Any]) -> ConfiguredTool:
    if "min_chars" in bound:
        bound["min_chars"] = _check_min_chars(bound["min_chars"])
    return ConfiguredTool(fn=_page_text_tool.fn, settings=bound or None)


page_text = wrap_bound_tool(
    _page_text_tool,
    _configure_page_text,
    name="page_text",
    doc=(
        "Extract usable embedded PDF page text, normalized word boxes, and OCR-gate metadata without running OCR; "
        "standalone image files (`kind == 'image'`) are flagged `needs_ocr=True` with `reason='image'`.\n\n"
        "Returns `text` (empty when `needs_ocr` is True so broken-font or image-dominated pages are not indexed as "
        "clean text), `has_text`, `needs_ocr`, `reason`, `char_count`, `garbled` and `garbled_score` (advisory: "
        "letters unlike typical text in the page's script; never sets `needs_ocr`), `words` (empty list when "
        "`needs_ocr` is True), and a page `cite`.\n"
        "Pass `min_chars=` to set the minimum character count required before a page passes without OCR (default 1)."
    ),
)


def _match_ocr_lines(
    lines: Sequence[Mapping[str, Any]],
    needle: str,
    page_num: int | None,
    *,
    match_case: bool,
) -> list[laceleaf.Box]:
    """Return every exact measured OCR line box covered by normalized matches of `needle` (no horizontal clipping)."""
    prepared = prepare_ocr_lines(lines, page_num)
    seen: set[int] = set()
    out: list[laceleaf.Box] = []
    for group in match_prepared_line_index_groups(prepared, needle, match_case=match_case):
        for idx in group:
            if idx not in seen:
                seen.add(idx)
                box = prepared.parsed[idx][1]
                if box is not None:
                    out.append(box)
    return out


def page_boxes(
    source: str | Path | laceleaf.Page | laceleaf.File | laceleaf.Citation,
    phrase: str,
    *,
    page: int | None = None,
    lines: Sequence[Mapping[str, Any]] | None = None,
    match_case: bool = False,
) -> list[laceleaf.Box]:
    """Return normalized display-coordinate `laceleaf.Box` highlights for `phrase` on one PDF page or image.

    - When stored OCR `lines` are passed (non-empty), matches `phrase` against those line detections directly
      with zero OCR re-execution (accepts `page=None` for standalone images).
    - Otherwise searches selectable PDF text via PDFium (`FPDF_PageToDevice`), matching the exact CropBox and
      rotation rendered by `Bucket.render_page`.
    """
    if not isinstance(phrase, str) or not phrase.strip():
        return []
    needle = phrase.strip()
    if isinstance(source, laceleaf.Page):
        pdf_path: str | None = source.path
        page_num: int | None = source.number if page is None else page
    elif isinstance(source, laceleaf.File):
        pdf_path = source.path
        page_num = None if _is_image_file(source) and page is None else (1 if page is None else page)
    elif isinstance(source, laceleaf.Citation):
        pdf_path = source.path
        page_num = source.page if page is None else page
    else:
        pdf_path = str(source)
        page_num = 1 if page is None else page

    if lines:
        if page_num is not None and (type(page_num) is not int or page_num < 1):
            raise laceleaf.LaceleafError("invalid_argument", f"page must be a positive integer or None, not {page_num!r}")
        return _match_ocr_lines(lines, needle, page_num, match_case=match_case)

    if page_num is None or type(page_num) is not int or page_num < 1:
        raise laceleaf.LaceleafError("invalid_argument", f"page must be a positive integer, not {page_num!r}")
    if not pdf_path:
        return []
    return [box for match in pdf_text_matches(pdf_path, page_num, needle, match_case=match_case) for box in match]
