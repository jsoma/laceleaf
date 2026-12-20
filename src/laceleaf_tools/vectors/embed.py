"""Bundled text embedding tool: offline deterministic `hash` vectors or any LiteLLM embedding model.

`embed(...)` configures the per-row / per-page embedding tool. `Relation.semantic()` / `.hybrid()` embed the
query with the settings stored on the layer; `Embedder(...)` bundles the same settings as a tool plus a
query callable, and can be passed as an optional `embedder=` override.
"""
from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Any, ClassVar

import laceleaf
from laceleaf import ConfiguredTool
from laceleaf.search import semantic
from laceleaf.search.semantic import _REGISTRY as _REGISTRY
from laceleaf.search.semantic import EmbedderRef as EmbedderRef
from laceleaf.search.semantic import register_embedder as register_embedder
from laceleaf.search.semantic import unregister_embedder as unregister_embedder

from .._common._registry import wrap_bound_tool

__all__ = ["Embedder", "EmbedderRef", "embed", "register_embedder", "unregister_embedder"]

_DEFAULT_BATCH = 64


def _check_batch(batch: int | None) -> int | None:
    if batch is not None and (type(batch) is not int or batch < 1):
        raise laceleaf.LaceleafError("invalid_argument", "batch must be a positive whole number")
    return batch


def _resolve_dim(dim: int | None, dims: int | None) -> int | None:
    if dim is not None and dims is not None and dim != dims:
        raise laceleaf.LaceleafError("invalid_argument", "pass dim= or dims=, not two different values")
    return dim if dim is not None else dims


def _resolve_engine(engine: str | EmbedderRef | None, model: str | None) -> str:
    """`litellm` when a model is named, otherwise the offline `hash` engine."""
    if isinstance(engine, EmbedderRef):
        return engine.name
    if engine is not None:
        return engine
    return "litellm" if model is not None else "hash"


def _embed_version(settings: dict[str, Any]) -> str:
    resolved_dim = _resolve_dim(settings.get("dim"), settings.get("dims"))
    raw_engine = settings.get("engine")
    engine_name = _resolve_engine(raw_engine, settings.get("model"))
    cfg = semantic.config(engine_name, settings.get("model"), resolved_dim, settings.get("api_base"))
    effective: str | EmbedderRef = raw_engine if isinstance(raw_engine, EmbedderRef) else engine_name
    return _REGISTRY.version_tag(semantic.tag(cfg), {"engine": effective}, default="hash")


def _extract_unit_text(
    unit: Any, field: str
) -> tuple[laceleaf.Row | laceleaf.Page | laceleaf.Region, str, str | list[str] | laceleaf.Citation] | None:
    if isinstance(unit, (laceleaf.Page, laceleaf.Region)):
        text = unit.text()
        if not text.strip():
            return None
        return unit, text, unit.cite()
    if isinstance(unit, laceleaf.Row):
        raw = unit.get(field)
        if raw is None and field in unit:
            return None
        if not isinstance(raw, str):
            raise laceleaf.LaceleafError("invalid_argument", f"embed field {field!r} must contain text")
        if not raw.strip():
            return None
        existing_cite = unit.get("cite")
        cite: str | list[str] | laceleaf.Citation = (
            existing_cite if isinstance(existing_cite, (str, list)) and existing_cite else unit.cite(field=field)
        )
        return unit, raw, cite
    raise laceleaf.LaceleafError("invalid_argument", "embed runs over rows with a text column, PDF pages, or regions")


@laceleaf.tool(
    columns={"text": str, "vec": list[float], "embedder": str, "embedding_model": str},
    name="embed",
    tag=_embed_version,
)
def _embed_tool(
    unit: laceleaf.Row | laceleaf.Page | laceleaf.Region | laceleaf.Batch,
    *,
    field: str = "text",
    engine: str | EmbedderRef | None = None,
    model: str | None = None,
    dim: int | None = None,
    dims: int | None = None,
    api_base: str | None = None,
) -> dict[str, Any] | list[Any]:
    """Embed a row's text field, a PDF page, or a batch of them with a registered engine (`hash`, or `litellm` when `model=` is set).

    Carries each row's existing `cite` when present, otherwise cites the unit directly.
    """
    resolved_dim = _resolve_dim(dim, dims)
    engine_name = _resolve_engine(engine, model)
    _REGISTRY.get(engine if isinstance(engine, EmbedderRef) else engine_name)
    cfg = semantic.config(engine_name, model, resolved_dim, api_base)
    embedder_json = semantic.canonical_config_json(cfg)
    embedding_tag = semantic.tag(cfg)
    if isinstance(unit, laceleaf.Batch):
        valid: list[tuple[laceleaf.Row | laceleaf.Page | laceleaf.Region, str, str | list[str] | laceleaf.Citation]] = []
        for member in unit:
            extracted = _extract_unit_text(member, field)
            if extracted is not None:
                valid.append(extracted)
        if not valid:
            return []
        vectors = semantic.encode(cfg, [text for _, text, _ in valid])
        if len(vectors) != len(valid):
            raise laceleaf.LaceleafError(
                "tool_error",
                f"embedder {engine_name!r} returned {len(vectors)} vectors for {len(valid)} inputs",
            )
        return [
            member.result(
                text=text,
                vec=vec,
                embedder=embedder_json,
                embedding_model=embedding_tag,
                cite=cite,
            )
            for (member, text, cite), vec in zip(valid, vectors, strict=True)
        ]
    extracted = _extract_unit_text(unit, field)
    if extracted is None:
        return []
    _, text, cite = extracted
    return {
        "text": text,
        "vec": semantic.encode(cfg, [text])[0],
        "embedder": embedder_json,
        "embedding_model": embedding_tag,
        "cite": cite,
    }


def _configure_embed(bound: dict[str, Any]) -> ConfiguredTool:
    batch = _check_batch(bound.pop("batch", _DEFAULT_BATCH))
    resolved_dim = _resolve_dim(bound.get("dim"), bound.get("dims"))
    raw_engine = bound.get("engine")
    model = bound.get("model")
    if raw_engine is None:
        raw_engine = "litellm" if model is not None else "hash"
    entry, ref = _REGISTRY.bind(raw_engine)
    semantic.config(entry.name, model, resolved_dim, bound.get("api_base"))
    bound["engine"] = ref
    return ConfiguredTool(fn=_embed_tool.fn, settings=bound, batch=batch)


embed = wrap_bound_tool(
    _embed_tool,
    _configure_embed,
    name="embed",
    doc=(
        "Configure or run text embeddings; binds embedder identity into Laceleaf's recipe fingerprint.\n\n"
        "Engines: the offline `hash` engine by default, `litellm` when `model=` is set "
        '(`embed(model="openai/text-embedding-3-small")`, needs `laceleaf[llm]`), `e5_small` for local multilingual '
        "vectors (`laceleaf[e5]`), or a name from `register_embedder`. Search the layer with `rel.similar(query)`."
    ),
)
_embed_base_sig = inspect.signature(_embed_tool.fn)
embed.__signature__ = _embed_base_sig.replace(  # type: ignore[attr-defined]
    parameters=[
        *_embed_base_sig.parameters.values(),
        inspect.Parameter("batch", inspect.Parameter.KEYWORD_ONLY, default=_DEFAULT_BATCH, annotation=int | None),
    ]
)


@dataclass(frozen=True, slots=True)
class Embedder:
    """Configured embedding model: `.tool(field=...)` embeds rows/pages; `embedder(query)` embeds a query."""

    _is_embed_tool: ClassVar[bool] = True

    engine: str = "hash"
    dim: int | None = None
    model: str | None = None
    api_base: str | None = None

    def __init__(
        self,
        engine: str | EmbedderRef | None = None,
        *,
        dim: int | None = None,
        dims: int | None = None,
        model: str | None = None,
        api_base: str | None = None,
    ) -> None:
        resolved_dim = _resolve_dim(dim, dims)
        resolved_engine = _resolve_engine(engine, model)
        # Validate eagerly against the single shared embedder registry and semantic config rules.
        _REGISTRY.get(engine if isinstance(engine, EmbedderRef) else resolved_engine)
        semantic.config(resolved_engine, model, resolved_dim, api_base)
        object.__setattr__(self, "engine", resolved_engine)
        object.__setattr__(self, "dim", resolved_dim)
        object.__setattr__(self, "model", model)
        object.__setattr__(self, "api_base", api_base)

    @property
    def config(self) -> dict[str, Any]:
        return semantic.config(self.engine, self.model, self.dim, self.api_base)

    @property
    def tag(self) -> str:
        return semantic.tag(self.config)

    def tool(
        self,
        *,
        field: str = "text",
        column: str | None = None,
        batch: int | None = _DEFAULT_BATCH,
    ) -> ConfiguredTool:
        if column is not None and field not in ("text", column):
            raise laceleaf.LaceleafError("invalid_argument", "pass field= or column=, not two different values")
        chosen = column if column is not None else field
        return embed(
            field=chosen,
            engine=self.engine,
            model=self.model,
            dim=self.dim,
            api_base=self.api_base,
            batch=batch,
        )

    def __call__(self, text: str) -> list[float]:
        if not isinstance(text, str):
            raise laceleaf.LaceleafError("invalid_argument", f"query text must be a str, not {type(text).__name__}")
        return semantic.encode(self.config, [text], query=True)[0]
