"""LLM-first grounded occurrence finder (`find_mentions`) built on the shared `laceleaf_tools.extraction._evidence` layer.

Sends the full unit (with zero lossy keyword prefiltering) plus `what` and optional `instruction` to the model so it
captures explicit names, titles, aliases, and referring phrases (such as `"the defendant"` or `"the department"` when
context establishes they refer to the target). Shares `_evidence`'s input dispatch, attachment builder, retry/repair
loop, per-entry validation, and grounding ladder across PDFs, plain-text files, standalone images, regions, pages,
rows, and selections.
"""
from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal

from pydantic import TypeAdapter, ValidationError

import laceleaf
from laceleaf import ConfiguredTool
from laceleaf.units import Unit

from .._common._registry import copy_tool_metadata
from . import _evidence
from ._evidence import _AUTO_INPUT_MODE, CallConfig, Decoded, Evidence, EvidenceSpec, Issues, Shape
from .extract import (
    _REGISTRY,
    _VALID_INPUT_MODES,
    ExtractorRef,
    SourceSpec,
    _annotation_to_laceleaf_type,
    _error_lines,
    _normalize_source,
    _validate_flags,
)

__all__ = ["find_mentions"]

_MENTIONS_TOOL_VERSION: str = "2"
_VALID_GRANULARITIES: frozenset[str] = frozenset({"occurrence", "page", "document"})
_VALID_INPUTS: frozenset[str] = frozenset({"unit", "selection"})
_RESERVED_COLUMNS: frozenset[str] = frozenset(
    {"cite", "quote", "before_context", "after_context", "page", "bbox", "reasoning", "confidence"}
)


@dataclass(frozen=True, slots=True)
class _MentionColumns:
    """Validated, fingerprintable extra per-mention column definitions."""

    specs: tuple[tuple[str, Any, Any, str], ...] = ()  # (name, annotation, laceleaf_type, json_schema_str)

    def __laceleaf_fingerprint__(self) -> tuple[Any, ...]:
        return ("_MentionColumns", tuple((name, schema_str) for name, _, _, schema_str in self.specs))

    def laceleaf_columns(self) -> dict[str, Any]:
        return {name: laceleaf_type for name, _, laceleaf_type, _ in self.specs}

    def json_schemas(self) -> dict[str, Any]:
        return {name: json.loads(schema_str) for name, _, _, schema_str in self.specs}


def _normalize_columns(columns: Any) -> _MentionColumns:
    if columns is None:
        return _MentionColumns()
    if isinstance(columns, _MentionColumns):
        return columns
    if not isinstance(columns, Mapping):
        raise laceleaf.LaceleafError("invalid_argument", f"columns must be a mapping of column names to types, not {columns!r}")
    specs: list[tuple[str, Any, Any, str]] = []
    seen_lower: set[str] = set()
    for raw_name, ann in columns.items():
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise laceleaf.LaceleafError("invalid_argument", f"column names must be non-empty strings, got {raw_name!r}")
        name = raw_name.strip()
        low = name.lower()
        if low in _RESERVED_COLUMNS:
            raise laceleaf.LaceleafError(
                "invalid_argument",
                f"column name {name!r} is reserved by find_mentions; choose another column name",
            )
        if low in seen_lower:
            raise laceleaf.LaceleafError("invalid_argument", f"duplicate column name {name!r}")
        seen_lower.add(low)
        laceleaf_type = _annotation_to_laceleaf_type(name, ann)
        schema_str = json.dumps(TypeAdapter(ann).json_schema(), sort_keys=True)
        specs.append((name, ann, laceleaf_type, schema_str))
    return _MentionColumns(tuple(specs))


def _mention_columns(settings: Mapping[str, Any]) -> dict[str, Any]:
    cols: dict[str, Any] = {}
    if settings.get("granularity") == "page":
        cols["page"] = int
    extra = settings.get("columns")
    if isinstance(extra, _MentionColumns):
        cols.update(extra.laceleaf_columns())
    elif extra is not None:
        cols.update(_normalize_columns(extra).laceleaf_columns())
    if settings.get("reasoning", False):
        cols["reasoning"] = str
    if settings.get("confidence", False):
        cols["confidence"] = float
    return cols


def _build_system_prompt(
    spec: EvidenceSpec,
    what: str,
    instruction: str,
    cols: _MentionColumns,
    shape: Shape,
) -> str:
    body_lines = [
        '"before_context": <exact verbatim 3 to 8 words immediately before quote, or "" at start>',
        '"after_context": <exact verbatim 3 to 8 words immediately after quote, or "" at end>',
    ]
    for name, _, _, _ in cols.specs:
        body_lines.append(
            f'"{name}": <value as string (plain text for strings; JSON for numbers/booleans/lists; "" if absent)>'
        )
    entry = _evidence.entry_prompt(spec, shape, [], body_lines)
    lines = [
        "Find every occurrence in the source that refers to the target below and return strict JSON only.",
        f"Target: {what.strip()}",
        f'Return a JSON object {{"found": [...]}} where each element is {entry}.',
        'Return {"found": []} when the target is not mentioned.',
        (
            "Include explicit names, titles, aliases, and clear indirect or coreferential referring phrases "
            "(for example 'Mr. Epstein', 'the defendant', 'the department', or pronouns when context establishes "
            "they refer to the target), unless narrowed by the additional instructions below."
        ),
        "Skip passages where a similar generic phrase refers to a different entity.",
        (
            "Keep 'quote' tight to the referring phrase itself (the name, title, alias, or short noun phrase), "
            "and place the surrounding words in 'before_context' and 'after_context' so highlights stay compact "
            "and repeated phrases on the same page disambiguate to the exact span."
        ),
        (
            "Emit one separate entry per distinct occurrence, even if multiple mentions appear on the same page "
            "or line, and do not emit duplicate entries for the same span."
        ),
    ]
    if cols.specs:
        lines.append(f"Per-mention column schemas:\n{json.dumps(cols.json_schemas(), sort_keys=True)}")
    if instruction.strip():
        lines.append(f"Additional instructions: {instruction.strip()}")
    return "\n".join(lines)


def _coerce_wire_value(name: str, ann: Any, raw: Any) -> Any:
    if raw is None:
        return None
    if not isinstance(raw, str):
        return raw
    text = raw.strip()
    if not text:
        return None
    if _annotation_to_laceleaf_type(name, ann) is str:
        return text
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def _parse_context(entry: Mapping[str, Any], key: str, path: str, idx: int, issues: Issues) -> str:
    val = entry.get(key)
    if val is None:
        return ""
    if isinstance(val, str):
        return val
    issues.repair(f"{path}[{idx}].{key}", f"expected a string, got {type(val).__name__}")
    return ""


def _decode_mentions(
    entries: Sequence[Mapping[str, Any]],
    path: str,
    issues: Issues,
    *,
    cols: _MentionColumns,
) -> list[Decoded]:
    adapters = {name: TypeAdapter(ann) for name, ann, _, _ in cols.specs}
    kept: list[Decoded] = []
    for idx, entry in enumerate(entries):
        raw_quote = entry.get("quote")
        quote = raw_quote.strip() if isinstance(raw_quote, str) and raw_quote.strip() else None
        has_valid_bbox = _evidence._parse_bbox(entry.get("bbox")) is not None
        if quote is None and not has_valid_bbox:
            issues.repair(f"{path}[{idx}].quote", "supply a non-empty verbatim quote string")
            continue
        before_ctx = _parse_context(entry, "before_context", path, idx, issues)
        after_ctx = _parse_context(entry, "after_context", path, idx, issues)
        col_values: dict[str, Any] = {}
        col_errors: list[str] = []
        for name, ann, _, _ in cols.specs:
            coerced = _coerce_wire_value(name, ann, entry.get(name))
            if coerced is None:
                col_values[name] = None
                continue
            try:
                col_values[name] = adapters[name].dump_python(adapters[name].validate_python(coerced), mode="json")
            except ValidationError as e:
                col_values[name] = None
                for loc, msg in _error_lines(e):
                    suffix = f".{loc}" if loc else ""
                    issues.repair(f"{path}[{idx}].{name}{suffix}", msg)
                    col_errors.append(f"{name}{suffix}: {msg}")
        kept.append(
            Decoded(
                index=idx,
                label=None,
                data=col_values,
                error="; ".join(col_errors) or None,
                before_context=before_ctx,
                after_context=after_ctx,
            )
        )
    return kept


def _ocr_span_of(cite: laceleaf.Citation) -> tuple[int, int] | None:
    raw = (cite.meta or {}).get("ocr_span")
    if isinstance(raw, (list, tuple)) and len(raw) == 2 and type(raw[0]) is int and type(raw[1]) is int:
        return (raw[0], raw[1])
    return None


def _evidence_page(ev: Evidence) -> int | None:
    if ev.cites and ev.cites[0].page is not None:
        return ev.cites[0].page
    return ev.page


def _evidence_sort_key(ev: Evidence) -> tuple[Any, ...]:
    c = ev.cites[0]
    page_num = _evidence_page(ev)
    loc = c.location
    if isinstance(loc, laceleaf.TextSpan):
        offset_key: tuple[Any, ...] = (0, loc.start, loc.end, loc.field or "")
    elif (ocr_span := _ocr_span_of(c)) is not None:
        offset_key = (0, ocr_span[0], ocr_span[1], "")
    elif isinstance(loc, laceleaf.Box):
        offset_key = (1, round(loc.y0, 6), round(loc.x0, 6), "")
    else:
        offset_key = (2, 0, 0, c.unit_ref)
    return (c.file is None, c.file or "", page_num is None, page_num or 0, offset_key, c.unit_ref, c.ref)


def _span_key(ev: Evidence) -> tuple[str, tuple[Any, ...], tuple[tuple[int, int], ...] | None]:
    c = ev.cites[0]
    loc = c.location
    meta = c.meta or {}
    if isinstance(loc, laceleaf.TextSpan):
        return ("span", (c.unit_ref, loc.field, loc.page), loc.ranges)
    if (ocr_span := _ocr_span_of(c)) is not None:
        return ("ocr", (c.unit_ref, c.page), (ocr_span,))
    if isinstance(loc, laceleaf.Box) and meta.get("grounding") == "model_bbox":
        rect = (round(loc.x0, 6), round(loc.y0, 6), round(loc.x1, 6), round(loc.y1, 6))
        return ("box", (c.unit_ref, c.page, rect), None)
    grounding = str(meta.get("grounding") or "")
    attempted = _evidence._norm_context(str(meta.get("attempted_quote") or ev.quote or ""))
    before = _evidence._norm_context(ev.before_context or "")
    after = _evidence._norm_context(ev.after_context or "")
    return ("unloc", (c.unit_ref, c.page, grounding, attempted, before, after), None)


def _conf_rank(ev: Evidence) -> float:
    return ev.confidence if ev.confidence is not None else -1.0


def _merge_evidence(existing: Evidence, candidate: Evidence, cols: _MentionColumns) -> Evidence:
    winner, loser = (candidate, existing) if _conf_rank(candidate) > _conf_rank(existing) else (existing, candidate)
    if cols.specs:
        merged_data = dict(winner.data or {})
        loser_data = loser.data or {}
        for name, _, _, _ in cols.specs:
            if merged_data.get(name) is None and loser_data.get(name) is not None:
                merged_data[name] = loser_data[name]
        winner.data = merged_data
    return winner


def _dedupe_and_sort(items: Sequence[Evidence], cols: _MentionColumns) -> list[Evidence]:
    placed = [ev for ev in items if ev.cites]
    placed.sort(key=_evidence_sort_key)
    merged: list[Evidence] = []
    # Track active merged entries by bucket key; span/ocr buckets track (covered ranges, index_in_merged).
    span_buckets: dict[tuple[str, tuple[Any, ...]], list[tuple[set[tuple[int, int]], int]]] = {}
    exact_buckets: dict[tuple[str, tuple[Any, ...]], int] = {}
    for ev in placed:
        kind, bucket_key, span = _span_key(ev)
        if span is not None:
            entries = span_buckets.setdefault((kind, bucket_key), [])
            for ranges, idx in entries:
                if any(s < end and start < e for s, e in span for start, end in ranges):
                    merged[idx] = _merge_evidence(merged[idx], ev, cols)
                    ranges.update(span)
                    break
            else:
                entries.append((set(span), len(merged)))
                merged.append(ev)
        else:
            full_key = (kind, bucket_key)
            if full_key in exact_buckets:
                idx = exact_buckets[full_key]
                merged[idx] = _merge_evidence(merged[idx], ev, cols)
            else:
                exact_buckets[full_key] = len(merged)
                merged.append(ev)
    return merged


def _format_row(
    items: Sequence[Evidence],
    cols: _MentionColumns,
    *,
    include_reasoning: bool,
    include_confidence: bool,
    page: tuple[bool, int | None] = (False, None),
) -> dict[str, Any]:
    out: dict[str, Any] = {"cite": [c for ev in items for c in ev.cites]}
    include_page, page_val = page
    if include_page:
        out["page"] = page_val
    for name, _, _, _ in cols.specs:
        out[name] = next((val for ev in items if (val := (ev.data or {}).get(name)) is not None), None)
    if include_reasoning:
        reasons = list(dict.fromkeys(ev.reasoning for ev in items if ev.reasoning))
        out["reasoning"] = "\n".join(reasons) if reasons else None
    if include_confidence:
        confs = [ev.confidence for ev in items if ev.confidence is not None]
        out["confidence"] = max(confs) if confs else None
    return out


def _fold_mentions(
    groups: list[list[Evidence]],
    *,
    granularity: Literal["occurrence", "page", "document"],
    cols: _MentionColumns,
    reasoning: bool,
    confidence: bool,
) -> list[dict[str, Any]]:
    raw = [ev for grp in groups for ev in grp]
    items = _dedupe_and_sort(raw, cols)
    if not items:
        return []
    if granularity == "occurrence":
        return [
            _format_row([ev], cols, include_reasoning=reasoning, include_confidence=confidence)
            for ev in items
        ]
    if granularity == "page":
        page_groups: dict[tuple[str | None, int | None, str], list[Evidence]] = {}
        for ev in items:
            c = ev.cites[0]
            pnum = _evidence_page(ev)
            key = (c.file, pnum, "" if pnum is not None else c.unit_ref)
            page_groups.setdefault(key, []).append(ev)
        return [
            _format_row(
                grp,
                cols,
                include_reasoning=reasoning,
                include_confidence=confidence,
                page=(True, key[1]),
            )
            for key, grp in page_groups.items()
        ]
    doc_groups: dict[str | None, list[Evidence]] = {}
    for ev in items:
        doc_groups.setdefault(ev.cites[0].file, []).append(ev)
    return [
        _format_row(grp, cols, include_reasoning=reasoning, include_confidence=confidence)
        for grp in doc_groups.values()
    ]


def _mentions_spec(
    what: str,
    instruction: str,
    *,
    granularity: Literal["occurrence", "page", "document"],
    cols: _MentionColumns,
    reasoning: bool,
    confidence: bool,
) -> EvidenceSpec:
    entry_body: dict[str, Any] = {
        "before_context": {"type": "string"},
        "after_context": {"type": "string"},
        **{name: {"type": "string"} for name, _, _, _ in cols.specs},
    }

    def prompt(shape: Shape) -> str:
        return _build_system_prompt(spec, what, instruction, cols, shape)

    spec = EvidenceSpec(
        name="FindMentions",
        tool="find_mentions",
        system_prompt=prompt,
        entry_lead={},
        entry_body=entry_body,
        decode=lambda entries, path, issues: _decode_mentions(entries, path, issues, cols=cols),
        fold=lambda groups: _fold_mentions(
            groups, granularity=granularity, cols=cols, reasoning=reasoning, confidence=confidence
        ),
        multi=False,
        many_rows=True,
        reasoning=reasoning,
        confidence=confidence,
    )
    return spec


def _validate_mentions_args(  # noqa: PLR0913
    *,
    what: Any,
    columns: Any,
    instruction: Any,
    granularity: Any,
    reasoning: Any,
    confidence: Any,
    input_mode: Any,
    dpi: Any,
    retries: Any,
    max_tokens: Any,
    include_text: Any,
    input: Any,
) -> tuple[
    str,
    _MentionColumns,
    str,
    Literal["occurrence", "page", "document"],
    bool,
    bool,
    str,
    int,
    int,
    int | None,
    bool,
    Literal["unit", "selection"],
]:
    if not isinstance(what, str) or not what.strip():
        raise laceleaf.LaceleafError("invalid_argument", "what must be a non-empty string")
    if not isinstance(instruction, str):
        raise laceleaf.LaceleafError("invalid_argument", f"instruction must be a string, not {instruction!r}")
    if granularity not in _VALID_GRANULARITIES:
        raise laceleaf.LaceleafError(
            "invalid_argument",
            f"unsupported granularity {granularity!r}; expected {sorted(_VALID_GRANULARITIES)}",
        )
    _validate_flags(reasoning=reasoning, confidence=confidence, include_text=include_text)
    eff_input_mode: str = _AUTO_INPUT_MODE if input_mode is None else input_mode
    if eff_input_mode not in _VALID_INPUT_MODES:
        raise laceleaf.LaceleafError(
            "invalid_argument",
            f"unsupported input_mode {input_mode!r}; expected {sorted(_VALID_INPUT_MODES)}",
        )
    if type(dpi) is not int or dpi <= 0:
        raise laceleaf.LaceleafError("invalid_argument", f"dpi must be a positive integer, not {dpi!r}")
    if type(retries) is not int or retries < 0:
        raise laceleaf.LaceleafError("invalid_argument", f"retries must be a non-negative integer, not {retries!r}")
    if max_tokens is not None and (isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens <= 0):
        raise laceleaf.LaceleafError("invalid_argument", f"max_tokens must be a positive integer or None, not {max_tokens!r}")
    if input not in _VALID_INPUTS:
        raise laceleaf.LaceleafError("invalid_argument", f"input must be 'unit' or 'selection', not {input!r}")
    norm_cols = _normalize_columns(columns)
    return (
        what.strip(),
        norm_cols,
        instruction,
        granularity,
        reasoning,
        confidence,
        eff_input_mode,
        dpi,
        retries,
        max_tokens,
        include_text,
        input,
    )


@laceleaf.tool(
    name="find_mentions",
    columns=_mention_columns,
    reference_args=("source",),
    tag=_REGISTRY.version_tag_fn(_MENTIONS_TOOL_VERSION, default="litellm"),
    paid=True,
)
def _find_mentions_tool(  # noqa: PLR0913
    unit: Unit,
    *,
    what: str,
    columns: Any = None,
    instruction: str = "",
    granularity: Literal["occurrence", "page", "document"] = "occurrence",
    reasoning: bool = False,
    confidence: bool = False,
    source: Any = None,
    engine: str | ExtractorRef = "litellm",
    model: str | None = None,
    input_mode: str = "text",
    dpi: int = 150,
    retries: int = 1,
    max_tokens: int | None = None,
    include_text: bool = True,
) -> list[dict[str, Any]]:
    norm_what, norm_cols, norm_inst, norm_gran, norm_reas, norm_conf, norm_mode, norm_dpi, norm_retries, norm_max, norm_inc, _ = (
        _validate_mentions_args(
            what=what,
            columns=columns,
            instruction=instruction,
            granularity=granularity,
            reasoning=reasoning,
            confidence=confidence,
            input_mode=input_mode,
            dpi=dpi,
            retries=retries,
            max_tokens=max_tokens,
            include_text=include_text,
            input="unit",
        )
    )
    engine_ref = engine if isinstance(engine, ExtractorRef) else None
    entry = _REGISTRY.get(engine)
    cfg = CallConfig(
        entry=entry,
        model=model,
        api_base=engine_ref.api_base if engine_ref is not None else None,
        api_key=engine_ref.api_key if engine_ref is not None else None,
        source=source,
        input_mode=norm_mode,
        dpi=norm_dpi,
        retries=norm_retries,
        max_tokens=norm_max,
        include_text=norm_inc,
    )
    spec = _mentions_spec(
        norm_what,
        norm_inst,
        granularity=norm_gran,
        cols=norm_cols,
        reasoning=norm_reas,
        confidence=norm_conf,
    )
    res = _evidence.run(unit, spec, cfg)
    assert isinstance(res, list)
    return res


def find_mentions(  # noqa: PLR0913
    what: str,
    *,
    columns: Mapping[str, Any] | None = None,
    instruction: str = "",
    granularity: Literal["occurrence", "page", "document"] = "occurrence",
    reasoning: bool = False,
    confidence: bool = False,
    source: SourceSpec = None,
    engine: str | ExtractorRef = "litellm",
    model: str | None = None,
    api_base: str | None = None,
    api_key: str | None = None,
    input_mode: str | None = None,
    dpi: int = 150,
    retries: int = 1,
    max_tokens: int | None = None,
    include_text: bool = True,
    input: Literal["unit", "selection"] = "unit",
) -> ConfiguredTool:
    """Configure LLM-first grounded occurrence search over PDFs, regions, images, text files, pages, rows, or selections.

    Sends the full unit (with zero lossy keyword prefiltering) plus `what` and optional `instruction` to the model so it
    can locate explicit names, titles, aliases, and referring phrases (such as `"the defendant"` or `"the department"`
    when context establishes they refer to the target) while skipping homonymous phrases referring to other entities.

    - `columns={...}` adds typed per-mention columns (e.g. `{"role": str, "amount": float | None, "kind": Literal["direct", "alias"]}`).
      Validation is soft per entry and per column: an invalid value on one column becomes `None` with `meta["value_error"]`
      without discarding sibling columns or sibling occurrences.
    - `granularity="occurrence"` (default): emits 1 row per unique mention sorted by `(file, page, offset)`, merging
      duplicate or overlapping spans on the same page/unit (keeping the higher confidence).
    - `granularity="page"`: emits 1 row per matching page with a `page: int` column (for `File` and `per("file")` runs)
      and every occurrence citation on that page in `cite`. On per-page sources that already carry `page` as a natural
      key (`b.pages(...)`, `b["page_text"]`), use `granularity="document"` to fold one page's mentions into one row.
    - `granularity="document"`: emits 1 row per matching document/unit (0 rows when nothing is found), folding all
      occurrence citations in `(page, offset)` order.
    - `reasoning=True` / `confidence=True` (off by default) add `reasoning: str` (placed before `quote` on the wire)
      and `confidence: float` in `[0.0, 1.0]` both as output columns and in each citation's `meta`.
    - Shares `laceleaf_tools.extract`'s extractor registry (`engine="litellm"` default or `register_extractor(...)`),
      input dispatch, Region crop isolation, OCR grounding (`grounding="ocr_match"`), and usage/cost tracking.
    """
    norm_what, norm_cols, norm_inst, norm_gran, norm_reas, norm_conf, norm_mode, norm_dpi, norm_retries, norm_max, norm_inc, norm_input = (
        _validate_mentions_args(
            what=what,
            columns=columns,
            instruction=instruction,
            granularity=granularity,
            reasoning=reasoning,
            confidence=confidence,
            input_mode=input_mode,
            dpi=dpi,
            retries=retries,
            max_tokens=max_tokens,
            include_text=include_text,
            input=input,
        )
    )
    entry, engine_ref = _REGISTRY.bind(engine)
    if api_base is not None or api_key is not None:
        engine_ref = replace(
            engine_ref,
            api_base=api_base if api_base is not None else engine_ref.api_base,
            api_key=api_key if api_key is not None else engine_ref.api_key,
        )
    if entry.name == "litellm" and (not isinstance(model, str) or not model.strip()):
        raise laceleaf.LaceleafError(
            "invalid_argument",
            "model= is required for the default 'litellm' extractor, e.g. model='openai/gpt-4.1-mini'",
        )
    return ConfiguredTool(
        fn=_find_mentions_tool.fn,
        input=norm_input,
        settings={
            "what": norm_what,
            "columns": norm_cols,
            "instruction": norm_inst,
            "granularity": norm_gran,
            "reasoning": norm_reas,
            "confidence": norm_conf,
            "source": _normalize_source(source, norm_mode),
            "engine": engine_ref,
            "model": model,
            "input_mode": norm_mode,
            "dpi": norm_dpi,
            "retries": norm_retries,
            "max_tokens": norm_max,
            "include_text": norm_inc,
        },
    )


copy_tool_metadata(find_mentions, _find_mentions_tool, copy_signature=False)
