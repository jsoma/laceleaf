"""Embedder registry, built-in encoders, and vector validation / normalization helpers.

An embedder is registered under a lowercase name and version. Layers produced by `laceleaf_tools.embed` store,
on every row, the canonical JSON embedder configuration (`embedder`: engine, model, dim, api_base) and its
fingerprint (`embedding_model`). Built-in engines are the offline deterministic signed feature hasher (`hash`),
LiteLLM's adapter (`litellm`, whose `laceleaf_tools._common._llm` implementation is imported on first use) and the local
multilingual E5-small model (`e5_small`, whose `laceleaf_tools.vectors.e5` implementation is imported on first use).
Search queries are encoded with `query=True`, stored texts without it, so an embedder that declares `query` can
treat the two sides differently (E5 prefixes "query: " or "passage: ").
"""
from __future__ import annotations

import functools
import inspect
import json
import math
import numbers
import re
import sys
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from hashlib import blake2b
from pathlib import Path
from typing import Any, cast

import numpy as np

from ..core.registry import EngineRef, EngineRegistry
from ..errors import LaceleafError, import_optional
from ..schema import digest
from ..units import File, Page, Region, Row
from .vectors import unit_rows

Encode = Callable[..., Sequence[Sequence[float]]]

_BUILTIN_EMBEDDERS: frozenset[str] = frozenset({"hash", "litellm", "e5_small"})
_EMBEDDER_OPTIONS: frozenset[str] = frozenset({"model", "dim", "api_base"})
_EMBEDDER_NAME_RE: re.Pattern[str] = re.compile(r"[a-z][a-z0-9_]*")


@functools.cache
def marks() -> str:
    """Regex class body of every Unicode combining mark (category M), which `re` has no `\\p{M}` for. Built on
    first use: scanning the code space takes about 30 ms."""
    ranges: list[list[int]] = []
    for cp in [*range(0x300, 0x20000), *range(0xE0100, 0xE01F0)]:
        if unicodedata.category(chr(cp)).startswith("M"):
            if ranges and ranges[-1][1] == cp - 1:
                ranges[-1][1] = cp
            else:
                ranges.append([cp, cp])
    return "".join(f"\\U{a:08x}" if a == b else f"\\U{a:08x}-\\U{b:08x}" for a, b in ranges)


@functools.cache
def word_re() -> re.Pattern[str]:
    """`\\w+` that also keeps combining marks (Devanagari vowel signs, Thai tone marks, Arabic harakat) in the word."""
    return re.compile(rf"(?:\w|[{marks()}])+")
_ASCII_WORD_RE: re.Pattern[str] = re.compile(r"\w+", re.ASCII)
_CJK_NAME_PREFIXES: tuple[str, ...] = ("CJK", "HIRAGANA", "KATAKANA", "HANGUL")


@dataclass(frozen=True, slots=True)
class EmbedderRef(EngineRef):
    """Fingerprintable embedder identity bound into tool settings so engine updates participate in Laceleaf recipes."""


_REGISTRY: EngineRegistry[EmbedderRef] = EngineRegistry(
    label="embedder",
    allowed_options=_EMBEDDER_OPTIONS,
    ref_type=EmbedderRef,
    name_pattern=_EMBEDDER_NAME_RE,
    protected=_BUILTIN_EMBEDDERS,
)


def register_embedder(
    name: str,
    encode: Encode,
    *,
    version: str | int = "1",
) -> None:
    """Register `encode(items, *, model=None, dim=None, api_base=None, query=False) -> vectors`.

    Like OCR engines and extractors, options arrive as keyword arguments: `encode` gets each of `model`,
    `dim` and `api_base` that it declares (or all of them through `**kwargs`) and that the layer set.
    It also gets `query=True` when it names a `query` parameter and the items are search queries (`similar`,
    `similar_each`, hybrid search, `Embedder(...)("text")`); stored texts are encoded without it.
    Bump `version` whenever the same configuration would produce different vectors.
    """
    _check_encode_signature(name, encode)
    _REGISTRY.register(name, encode, version=version)


@functools.lru_cache(maxsize=64)
def _declares_query(fn: Any) -> bool:
    """True when `fn` names a keyword-capable `query` parameter (a bare `**kwargs` does not count)."""
    try:
        param = inspect.signature(fn).parameters.get("query")
    except (TypeError, ValueError):
        return False
    return param is not None and param.kind in (inspect.Parameter.KEYWORD_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)


def _check_encode_signature(name: str, fn: Any) -> None:
    try:
        params = list(inspect.signature(fn).parameters.values())
    except (TypeError, ValueError):
        return
    positional = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    required = [
        p.name for p in params[1:]
        if p.default is inspect.Parameter.empty
        and (p.kind in positional or (p.kind is inspect.Parameter.KEYWORD_ONLY and p.name not in _EMBEDDER_OPTIONS))
    ]
    if required:
        raise LaceleafError(
            "invalid_argument",
            f"embedder {name!r} must take (items, *, model=None, dim=None, api_base=None, query=False); "
            f"it also requires {', '.join(required)}",
        )


def unregister_embedder(name: str) -> None:
    """Unregister a custom embedder (built-in embedders cannot be unregistered)."""
    _REGISTRY.unregister(name)


def config(
    engine: str = "hash",
    model: str | None = None,
    dim: int | None = None,
    api_base: str | None = None,
) -> dict[str, Any]:
    if not isinstance(engine, str) or _REGISTRY.lookup(engine) is None:
        raise LaceleafError(
            "invalid_argument",
            f"no embedder is registered as {engine!r}; available: {list(_REGISTRY.names())}",
        )
    if dim is not None and (type(dim) is not int or dim < 1):
        raise LaceleafError("invalid_argument", f"dim must be a positive integer, not {dim!r}")
    if model is not None and (not isinstance(model, str) or not model.strip()):
        raise LaceleafError("invalid_argument", f"model must be a non-empty string, not {model!r}")
    if api_base is not None and (not isinstance(api_base, str) or not api_base.strip()):
        raise LaceleafError("invalid_argument", f"api_base must be a non-empty string, not {api_base!r}")
    return {"engine": engine, "model": model, "dim": dim, "api_base": api_base}


def canonical_config_json(cfg: dict[str, Any]) -> str:
    return json.dumps(cfg, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def tag(cfg: dict[str, Any]) -> str:
    """`<engine>@<version>/<digest of canonical config>`: preserves dims, api_base, and colon-tagged models."""
    engine = cfg.get("engine")
    found = _REGISTRY.lookup(engine) if isinstance(engine, str) else None
    if found is None:
        raise LaceleafError(
            "invalid_argument",
            f"no embedder is registered as {engine!r}; available: {list(_REGISTRY.names())}",
        )
    return f"{found.name}@{found.version}/{digest(canonical_config_json(cfg))}"


def encode(cfg: dict[str, Any], items: Sequence[Any], *, query: bool = False) -> list[list[float]]:
    """Vectors for `items` under `cfg`; `query=True` marks search queries for embedders that declare `query`."""
    engine = cfg.get("engine")
    found = _REGISTRY.lookup(engine) if isinstance(engine, str) else None
    if found is None:
        raise LaceleafError(
            "invalid_argument",
            f"no embedder is registered as {engine!r}; available: {list(_REGISTRY.names())}",
        )
    options: dict[str, Any] = {k: cfg[k] for k in found.options if cfg.get(k) is not None}
    if query and _declares_query(found.fn):
        options["query"] = True
    raw = found.fn(list(items), **options)
    if not isinstance(raw, Sequence) or len(raw) != len(items):
        raise LaceleafError(
            "tool_error",
            f"embedder {found.name!r} returned {len(raw) if isinstance(raw, Sequence) else type(raw).__name__} "
            f"vectors for {len(items)} inputs",
        )
    vectors = [[float(x) for x in vec] for vec in raw]
    expected_dim = cfg.get("dim")
    for vec in vectors:
        if not vec or not all(math.isfinite(x) for x in vec):
            raise LaceleafError("tool_error", f"embedder {found.name!r} returned an empty or non-finite vector")
        if expected_dim is not None and len(vec) != expected_dim:
            raise LaceleafError(
                "tool_error",
                f"embedder {found.name!r} returned dimension {len(vec)}, expected {expected_dim}",
            )
    return vectors


def _tokens(text: str) -> list[str]:
    """NFKC-normalized casefolded tokens across scripts; each CJK/Kana/Hangul character is its own token."""
    if text.isascii():
        return _ASCII_WORD_RE.findall(text.lower())
    norm = unicodedata.normalize("NFKC", text).casefold()
    if norm.isascii():
        return _ASCII_WORD_RE.findall(norm)
    out: list[str] = []
    for word in word_re().findall(norm):
        if word.isascii():
            out.append(word)
            continue
        run = ""
        for ch in word:
            if not ch.isascii() and unicodedata.name(ch, "").startswith(_CJK_NAME_PREFIXES):
                if run:
                    out.append(run)
                    run = ""
                out.append(ch)
            else:
                run += ch
        if run:
            out.append(run)
    return out


def _coerce_text_item(item: Any, engine: str) -> str:
    if isinstance(item, str):
        return item
    if isinstance(item, (Page, Region)):
        return item.text()
    if isinstance(item, File) and (item.kind == "text" or item.page_count is not None):
        return item.text()
    raise LaceleafError(
        "invalid_argument",
        f"the {engine!r} embedder only accepts text inputs, not {type(item).__name__}; "
        f"register a multimodal embedder or pass embedder= / a 1-D numpy vector",
    )


def _hash_encode(items: Sequence[Any], *, dim: int | None = None) -> list[list[float]]:
    """Offline deterministic signed feature hashing (two buckets per token, L2-normalized)."""
    dim = int(dim) if dim is not None else 256
    out: list[list[float]] = []
    for item in items:
        text = _coerce_text_item(item, "hash")
        vec = [0.0] * dim
        for token in _tokens(text):
            raw = blake2b(token.encode("utf-8"), digest_size=16).digest()
            for part in (raw[:8], raw[8:]):
                h = int.from_bytes(part, "big")
                vec[h % dim] += 1.0 if (h >> 63) & 1 else -1.0
        norm = math.sqrt(sum(v * v for v in vec))
        out.append([v / norm for v in vec] if norm > 0.0 else vec)
    return out


def _litellm_encode(
    items: Sequence[Any], *, model: str | None = None, dim: int | None = None, api_base: str | None = None
) -> list[list[float]]:
    llm = import_optional(
        "laceleaf_tools._common._llm",
        "The 'litellm' embedder needs laceleaf_tools and the 'llm' extra. Install it with python -m pip install 'laceleaf[llm]'.",
    )
    return cast(list[list[float]], llm.litellm_encode(items, model=model, dim=dim, api_base=api_base))


def _e5_small_encode(items: Sequence[Any], *, query: bool = False) -> list[list[float]]:
    e5 = import_optional(
        "laceleaf_tools.vectors.e5",
        "The 'e5_small' embedder needs laceleaf_tools and the 'e5' extra. Install it with python -m pip install 'laceleaf[e5]'.",
    )
    return cast(list[list[float]], e5.encode(items, query=query))


register_embedder("hash", _hash_encode, version="2")
register_embedder("litellm", _litellm_encode, version="1")
register_embedder("e5_small", _e5_small_encode, version="1")


def _is_pil_image(obj: object) -> bool:
    if "PIL.Image" not in sys.modules:
        return False
    from PIL import Image

    return isinstance(obj, Image.Image)


def _validate_ndarray_vector(arr: Any) -> Any:
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.number) or np.issubdtype(arr.dtype, np.complexfloating):
        raise LaceleafError("invalid_argument", f"vector ndarray must have a real numeric dtype, not {arr.dtype}")
    if arr.ndim != 1 or arr.shape[0] == 0:
        raise LaceleafError("invalid_argument", f"vector ndarray must be non-empty 1-D, not shape {arr.shape}")
    out = np.asarray(arr, dtype=np.float64)
    if not np.all(np.isfinite(out)):
        raise LaceleafError("invalid_argument", "query vector must contain only finite values")
    return out


def _coerce_numeric_vector(raw: Any, label: str) -> Any:
    if isinstance(raw, np.ndarray):
        return _validate_ndarray_vector(raw)
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes, bytearray)):
        vals: list[float] = []
        for x in raw:
            if isinstance(x, bool) or not isinstance(x, numbers.Real):
                raise LaceleafError("invalid_argument", f"{label} must contain real numeric values")
            fv = float(x)
            if not math.isfinite(fv):
                raise LaceleafError("invalid_argument", f"{label} must contain only finite values")
            vals.append(fv)
        if not vals:
            raise LaceleafError("invalid_argument", f"{label} must not be empty")
        return np.asarray(vals, dtype=np.float64)
    raise LaceleafError("invalid_argument", f"{label} must be a non-empty 1-D numeric vector")


def _is_numeric_vector_seq(obj: Any) -> bool:
    """Return True for a non-empty list or tuple of real numbers (excluding bool)."""
    return (
        isinstance(obj, (list, tuple))
        and len(obj) > 0
        and all(isinstance(x, numbers.Real) and not isinstance(x, bool) for x in obj)
    )


def _extract_direct_vector(item: Any, vector_column: str) -> Any | None:
    """Return a validated 1-D float64 ndarray if `item` carries a vector directly, else None if it needs embedding."""
    if isinstance(item, np.ndarray):
        return _validate_ndarray_vector(item)
    if _is_numeric_vector_seq(item):
        return _coerce_numeric_vector(item, "query vector")
    if isinstance(item, Row):
        if vector_column in item:
            raw = item[vector_column]
            if raw is None:
                raise LaceleafError("invalid_argument", f"row {item.ref!r} has a NULL {vector_column!r} vector")
            return _coerce_numeric_vector(raw, f"row[{vector_column!r}]")
        return None
    if isinstance(item, str):
        if not item.strip():
            raise LaceleafError("invalid_argument", "query must be a non-empty string")
        return None
    if isinstance(item, (Path, File, Page, Region)) or _is_pil_image(item):
        return None
    raise LaceleafError(
        "invalid_argument",
        f"unsupported query item of type {type(item).__name__}; expected str, 1-D numpy.ndarray, "
        f"1-D numeric sequence (list/tuple), PIL.Image.Image, Path, File, Page, Region, or Row",
    )


def _is_laceleaf_embedder(obj: Any) -> bool:
    return getattr(obj, "_is_embed_tool", False) is True and hasattr(obj, "config") and hasattr(obj, "tag")


def _call_explicit_embedder(embedder: Any, items: Sequence[Any]) -> list[Any]:
    if not callable(embedder):
        raise LaceleafError("invalid_argument", "embedder must be callable")
    if _is_laceleaf_embedder(embedder):
        return [np.asarray(v, dtype=np.float64) for v in encode(embedder.config, items, query=True)]
    out: list[Any] = []
    for item in items:
        raw = embedder(item)
        try:
            vec = _coerce_numeric_vector(raw, "query embedder output")
        except LaceleafError as exc:
            raise LaceleafError("tool_error", str(exc)) from None
        out.append(vec)
    return out


def _unit_mean(vecs: Sequence[Any]) -> Any:
    return np.mean(unit_rows(np.asarray(vecs, dtype=np.float64)), axis=0)


def _combine_steering(pos_vecs: Sequence[Any], neg_vecs: Sequence[Any]) -> list[float]:
    qvec = _unit_mean(pos_vecs)
    if neg_vecs:
        qvec = qvec - _unit_mean(neg_vecs)
    if not np.all(np.isfinite(qvec)):
        raise LaceleafError("invalid_argument", "combined steering vector is not finite")
    return [float(x) for x in qvec.tolist()]
