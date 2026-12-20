"""Shared LiteLLM / OpenRouter helpers for bundled `laceleaf_tools` tools and the lazy `litellm` embedder."""
from __future__ import annotations

import math
import urllib.parse
from collections.abc import Mapping, Sequence
from typing import Any

from laceleaf import offline as offline_mod
from laceleaf.errors import LaceleafError, import_optional
from laceleaf.pipeline.usage import report_usage
from laceleaf.search.embedders import _coerce_text_item


def is_openrouter_model(model: str, api_base: str | None = None) -> bool:
    """Return True when `model` or `api_base` targets OpenRouter."""
    if model.strip().lower().startswith("openrouter/"):
        return True
    if isinstance(api_base, str) and api_base.strip():
        host = (urllib.parse.urlparse(api_base.strip()).hostname or "").lower()
        return host == "openrouter.ai" or host.endswith(".openrouter.ai")
    return False


def _extract_response_cost(used: Any) -> float | None:
    raw: Any
    if isinstance(used, Mapping):
        raw = used.get("cost")
    else:
        raw = getattr(used, "cost", None)
        if raw is None:
            extra = getattr(used, "model_extra", None)
            if isinstance(extra, Mapping):
                raw = extra.get("cost")
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(raw) or raw < 0:
        return None
    return 0.0 if raw == 0 else float(raw)


def report_response(model: str, response: Any, *, completion: bool = True) -> None:
    """Report the `usage` (tokens and provider-reported `usage.cost`) a LiteLLM (OpenAI-shaped) response carries."""
    def field(obj: Any, name: str) -> Any:
        return obj.get(name) if isinstance(obj, Mapping) else getattr(obj, name, None)

    used = field(response, "usage")
    if used is None:
        return
    tokens_in = field(used, "prompt_tokens")
    tokens_out = field(used, "completion_tokens") if completion else None
    cost = _extract_response_cost(used)
    report_usage(
        model,
        tokens_in if type(tokens_in) is int and tokens_in >= 0 else None,
        tokens_out if type(tokens_out) is int and tokens_out >= 0 else None,
        cost=cost,
    )


def _order_embedding_entries(entries: list[tuple[Any, list[float]]], expected_len: int) -> list[list[float]]:
    ordered: list[list[float] | None] = [None] * expected_len
    for idx, vec in entries:
        if type(idx) is not int or idx < 0 or idx >= expected_len:
            raise LaceleafError(
                "tool_error",
                f"embedder 'litellm' returned invalid embedding index {idx!r} for {expected_len} inputs",
            )
        if ordered[idx] is not None:
            raise LaceleafError(
                "tool_error",
                f"embedder 'litellm' returned duplicate embedding index {idx}",
            )
        ordered[idx] = vec
    return [vec for vec in ordered if vec is not None]


def request(litellm: Any, *, model: str, embedding: bool = False, **kwargs: Any) -> Any:
    if is_openrouter_model(model, kwargs.get("api_base")):
        kwargs["extra_body"] = {"usage": {"include": True}}
    call = litellm.embedding if embedding else litellm.completion
    try:
        response = call(model=model, **kwargs)
    except (TimeoutError, ConnectionError) as exc:
        # LiteLLM owns its transport retries.
        exc.retries_exhausted = True
        raise
    report_response(model, response, completion=not embedding)
    return response


def litellm_encode(
    items: Sequence[Any], *, model: str | None = None, dim: int | None = None, api_base: str | None = None
) -> list[list[float]]:
    """`litellm.embedding` with a `provider/name` model; LiteLLM reads the provider's standard key env var."""
    if not model:
        raise LaceleafError("invalid_argument", "model= is required for the 'litellm' embedder, e.g. 'openai/text-embedding-3-small'")
    offline_mod.check_litellm_offline(model, api_base, op="embed(engine='litellm')")
    texts = [_coerce_text_item(item, "litellm") for item in items]
    litellm = import_optional(
        "litellm",
        "The 'litellm' embedder needs litellm. Install it with python -m pip install 'laceleaf[llm]'.",
    )

    extra: dict[str, Any] = {"dimensions": dim} if dim is not None else {}
    response = request(litellm, model=model, input=texts, api_base=api_base, embedding=True, **extra)
    raw_data = response.data
    if (
        not isinstance(raw_data, Sequence)
        or isinstance(raw_data, (str, bytes, bytearray))
        or len(raw_data) != len(texts)
    ):
        got: Any = (
            len(raw_data)
            if isinstance(raw_data, Sequence) and not isinstance(raw_data, (str, bytes, bytearray))
            else type(raw_data).__name__
        )
        raise LaceleafError("tool_error", f"embedder 'litellm' returned {got} vectors for {len(texts)} inputs")
    entries: list[tuple[Any, list[float]]] = []
    has_index = False
    for item in raw_data:
        if isinstance(item, Mapping):
            idx = item.get("index")
            raw_vec = item["embedding"]
        else:
            idx = getattr(item, "index", None)
            raw_vec = item.embedding
        if idx is not None:
            has_index = True
        entries.append((idx, [float(x) for x in raw_vec]))
    if not has_index:
        return [vec for _, vec in entries]
    return _order_embedding_entries(entries, len(texts))


def model_max_tokens(litellm: Any, model: str) -> int | None:
    """The model's own output ceiling, so a long page or transcript is not cut off by a lower provider default;
    None (the provider's default) when LiteLLM does not know it."""
    try:
        ceiling = litellm.get_model_info(model).get("max_output_tokens")
    except Exception:
        return None
    return ceiling if isinstance(ceiling, int) and ceiling > 0 else None


def completion_text(response: Any, label: str, *, subject: str) -> str:
    """The text of a LiteLLM completion's first choice; a refusal, a cut-off or filtered reply, no choices, or
    non-text content is a LaceleafError `invalid_result` naming `label` and the `subject` it was asked about."""
    def field(obj: Any, name: str) -> Any:
        return obj.get(name) if isinstance(obj, Mapping) else getattr(obj, name, None)

    choices = field(response, "choices")
    if not isinstance(choices, Sequence) or isinstance(choices, (str, bytes)) or not choices:
        raise LaceleafError("invalid_result", f"{label} returned no completion choices")
    message = field(choices[0], "message")
    refusal = field(message, "refusal")
    if isinstance(refusal, str) and refusal.strip():
        raise LaceleafError("invalid_result", f"{label} refused the {subject}: {refusal.strip()}")
    reason = field(choices[0], "finish_reason")
    if isinstance(reason, str) and reason.strip().lower() in ("length", "max_tokens", "content_filter"):
        raise LaceleafError("invalid_result", f"{label} stopped early (finish_reason={reason!r})")
    text = field(message, "content")
    if text is not None and not isinstance(text, str):
        raise LaceleafError("invalid_result", f"{label} returned non-text content")
    return text or ""
