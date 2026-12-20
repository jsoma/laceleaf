"""The shared path from a model's answer to grounded citations, used by the model tools in `laceleaf_tools`.

A tool describes itself with an `EvidenceSpec`: its system prompt, the keys it adds to one wire entry, a
decoder from one group of entries to labelled data, and a fold from grounded entries to result rows. This
module does everything else:

1. input dispatch: PDF and plain-text files, pages, rows (columns or a `Template`), and selections of pages
   or rows;
2. attachments: page headers, rendered pages, and the attachment page map for selected pages;
3. the call, retry and repair loop;
4. per-entry validation of quote, page, bbox, reasoning and confidence;
5. grounding: a valid model box, then a text match on the named page, then its OCR lines, then the page.

The wire format is flat: `{"found": [entry, ...]}`, or `{"items": [{"found": [...]}, ...]}` for a tool that
returns several items per unit. Each entry carries the tool's keys, `quote`, `page` and `bbox` when the input
has pages and boxes, and `reasoning` and `confidence` when the tool asks for them. The schema has no unions
and no optional keys, and its size does not grow with the tool's fields.
"""
from __future__ import annotations

import base64
import functools
import io
import json
import math
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePosixPath
from typing import Any

import laceleaf
from laceleaf.errors import import_optional
from laceleaf.media.blobs import (
    IMAGE_SUFFIXES,
    ensure,
    pdf_pages_text_and_sizes,
    render_pdf_page_image,
    render_pdf_page_png,
)
from laceleaf.media.byte_facts import blob_fact, page_size
from laceleaf.pdfs.ops import selected_pdf_bytes
from laceleaf.search.embedders import word_re
from laceleaf.units import (
    Unit,
    WholeUnit,
    _normalize_with_map,
    _parse_finite_float,
    find_normalized_spans,
    find_quote_spans,
    span_line_indices,
)
from laceleaf.units.region_geometry import OCR_CONTAINMENT_EPS, box_fully_inside

from .._common._ocr_lines import PreparedOcrLines, match_prepared_ocr_line_groups, prepare_ocr_lines
from .._common._registry import EngineEntry

_INSTALL_JINJA_HINT: str = "Template needs jinja2. Install it with python -m pip install 'laceleaf[llm]'."


def _jinja2() -> tuple[Any, Any]:
    jinja2 = import_optional("jinja2", _INSTALL_JINJA_HINT)
    jinja2_meta = import_optional("jinja2.meta", _INSTALL_JINJA_HINT)
    return jinja2, jinja2_meta


@functools.lru_cache(maxsize=1)
def _jinja_env_for(jinja2_mod: Any) -> Any:
    return jinja2_mod.Environment(undefined=jinja2_mod.StrictUndefined, autoescape=False)


def _jinja_env() -> Any:
    jinja2_mod, _ = _jinja2()
    return _jinja_env_for(jinja2_mod)


@functools.lru_cache(maxsize=256)
def _compile_jinja_template(text: str) -> Any:
    return _jinja_env().from_string(text)


def __getattr__(name: str) -> Any:
    if name == "_JINJA_ENV":
        return _jinja_env()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


type Box = tuple[float, float, float, float]


class _AutoInputMode(str):
    """Default `input_mode` marker: serializes as `'text'` while letting `Region` and image `File` default to `'images'`."""

    def __laceleaf_fingerprint__(self) -> tuple[str]:
        return ("_AutoInputMode",)


_AUTO_INPUT_MODE = _AutoInputMode("text")


class Template:
    """Jinja2 prompt template over row columns and upstream `Relation` kwargs (`StrictUndefined`)."""

    __slots__ = ("text", "layers", "variables")

    text: str
    layers: dict[str, Any]
    variables: tuple[str, ...]

    def __init__(self, text: str, **layers: Any) -> None:
        if not isinstance(text, str) or not text.strip():
            raise laceleaf.LaceleafError("invalid_argument", "Template requires a non-empty Jinja2 template string")
        jinja2_mod, jinja2_meta = _jinja2()
        env = _jinja_env_for(jinja2_mod)
        try:
            undeclared = jinja2_meta.find_undeclared_variables(env.parse(text))
        except jinja2_mod.TemplateSyntaxError as e:
            raise laceleaf.LaceleafError("invalid_argument", f"invalid Jinja2 Template: {e}") from None
        if not undeclared:
            raise laceleaf.LaceleafError("invalid_argument", "Template must reference at least one variable, e.g. '{{ text }}'")
        self.text = text
        self.layers = dict(layers)
        self.variables = tuple(sorted(undeclared))

    def __laceleaf_deps__(self) -> dict[str, Any]:
        return dict(self.layers)

    def __laceleaf_bind_deps__(self, bind: Callable[[Any], Any]) -> Template:
        out = object.__new__(Template)
        out.text = self.text
        out.layers = {k: bind(v) for k, v in self.layers.items()}
        out.variables = self.variables
        return out

    def __laceleaf_fingerprint__(self) -> tuple[Any, ...]:
        layer_sig = tuple(sorted((k, getattr(v, "name", str(v))) for k, v in self.layers.items()))
        return ("Template", self.text, layer_sig)

    def __repr__(self) -> str:
        if self.layers:
            parts = ", ".join(f"{k}={getattr(v, 'name', v)!r}" for k, v in sorted(self.layers.items()))
            return f"Template({self.text!r}, {parts})"
        return f"Template({self.text!r})"


# ---------------------------------------------------------------------------------------------------------------
# The tool's side: what it supplies, and what it gets back.


@dataclass(frozen=True, slots=True)
class Shape:
    """Which location keys the wire entry carries for this input: `page` for multi-page or paged-row input,
    `bbox` for PDF and image input."""

    page: bool
    bbox: bool


class Issues:
    """Problems found while decoding one response. A `repair` names the entry's label (None when no field can be
    named, such as an unknown field) and gets the retry; the retry may only fill or replace the labels it was
    asked about, and if it still has the problem the decoder's fallback stands. A `fail` (a malformed envelope)
    gets the retry and then fails the unit with `invalid_result`."""

    __slots__ = ("soft", "hard", "group")

    def __init__(self) -> None:
        self.soft: list[tuple[int, str | None, str]] = []   # (group index, label, feedback line)
        self.hard: list[str] = []
        self.group = 0

    def repair(self, path: str, message: str, label: str | None = None) -> None:
        self.soft.append((self.group, label, f"- {path}: {message}"))

    def fail(self, path: str, message: str) -> None:
        self.hard.append(f"- {path}: {message}")

    def __bool__(self) -> bool:
        return bool(self.soft or self.hard)

    def format(self) -> str:
        return _format_lines([*self.hard, *(line for _g, _l, line in self.soft)])


def _format_lines(lines: Iterable[str]) -> str:
    return "\n".join(dict.fromkeys(lines))


@dataclass(frozen=True, slots=True)
class Decoded:
    """One entry the tool keeps: its position in the group's `found` list, its citation label, and its data.
    `error` is set when the value still failed the tool's validation after the repair; `data` is then None."""

    index: int
    label: str | None
    data: Any
    error: str | None = None
    before_context: str | None = None
    after_context: str | None = None


@dataclass(slots=True)
class Evidence:
    """One kept entry after validation and grounding. `problem` is set when the entry's page or box was still
    invalid after the repair; its citations then cover the whole input and say so in `meta["location_error"]`."""

    label: str | None
    data: Any
    quote: str | None
    page: int | None
    bbox: Box | None
    reasoning: str | None = None
    confidence: float | None = None
    problem: str | None = None
    raw_page: Any = None
    raw_bbox: Any = None
    value_error: str | None = None
    before_context: str | None = None
    after_context: str | None = None
    cites: list[laceleaf.Citation] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class EvidenceSpec:
    """What a model tool supplies to the shared layer.

    - `name`: the response-format name sent to the engine.
    - `system_prompt(shape)`: the full system prompt for an input with this `Shape`.
    - `entry_lead` / `entry_body`: JSON-schema properties the tool adds to each wire entry, placed before and
      after `quote` (`reasoning`, when on, sits between the lead and `quote`).
    - `decode(entries, path, issues)`: turn one group's raw entries into the entries to keep. Report problems
      on `issues`; drop an entry by leaving it out. The layer validates quote, page, bbox, reasoning and
      confidence itself, only for the kept entries.
    - `fold(groups)`: turn each group's grounded `Evidence` into one result row.
    - `name` names the response schema; `tool` is the tool's name in error messages.
    """

    name: str
    tool: str
    system_prompt: Callable[[Shape], str]
    entry_lead: Mapping[str, Any]
    entry_body: Mapping[str, Any]
    decode: Callable[[Sequence[Mapping[str, Any]], str, Issues], list[Decoded]]
    fold: Callable[[list[list[Evidence]]], list[dict[str, Any]]]
    multi: bool = False
    many_rows: bool = False
    reasoning: bool = False
    confidence: bool = False
    grounded: bool = True


@dataclass(frozen=True, slots=True)
class CallConfig:
    """How to call the engine and read the input. `engine_options` are tool-specific engine keyword arguments
    (extract sends `schema` and `multi`), passed only when the engine accepts them."""

    entry: EngineEntry
    model: str | None
    api_base: str | None
    api_key: str | None
    source: Any
    input_mode: str
    dpi: int
    retries: int = 1
    max_tokens: int | None = None
    engine_options: Mapping[str, Any] = field(default_factory=dict)
    include_text: bool = True


# ---------------------------------------------------------------------------------------------------------------
# Wire schema


def response_format(spec: EvidenceSpec, shape: Shape) -> dict[str, Any]:
    """The JSON-schema `response_format` for `spec` on input of this shape."""
    entry: dict[str, Any] = dict(spec.entry_lead)
    if spec.reasoning:
        entry["reasoning"] = {"type": "string"}
    if spec.grounded:
        entry["quote"] = {"type": "string"}
    entry.update(spec.entry_body)
    if spec.grounded:
        if shape.page:
            entry["page"] = {"type": "integer"}
        if shape.bbox:
            entry["bbox"] = {"type": "array", "items": {"type": "number"}}
    if spec.confidence:
        entry["confidence"] = {"type": "number"}
    found = {
        "type": "object",
        "additionalProperties": False,
        "properties": {"found": {"type": "array", "items": {
            "type": "object", "additionalProperties": False, "properties": entry, "required": list(entry),
        }}},
        "required": ["found"],
    }
    root = found if not spec.multi else {
        "type": "object",
        "additionalProperties": False,
        "properties": {"items": {"type": "array", "items": found}},
        "required": ["items"],
    }
    return {"type": "json_schema", "json_schema": {"name": spec.name, "schema": root}}


def entry_prompt(spec: EvidenceSpec, shape: Shape, lead: Sequence[str], body: Sequence[str]) -> str:
    """The prompt's description of one wire entry, in wire order, from the tool's lead and body key lines."""
    parts = list(lead)
    if spec.reasoning:
        if spec.grounded:
            parts.append('"reasoning": <one short sentence on why the quote supports this entry>')
        else:
            parts.append('"reasoning": <one short sentence explaining this entry>')
    if spec.grounded:
        parts.append('"quote": <exact short verbatim excerpt from the source>')
    parts.extend(body)
    if spec.grounded:
        if shape.page:
            parts.append('"page": <1-based integer page number>')
        if shape.bbox:
            parts.append('"bbox": <[x0, y0, x1, y1] normalized 0.0-1.0, or [] if omitted>')
    if spec.confidence:
        parts.append('"confidence": <number from 0.0 to 1.0: how sure you are of this entry>')
    return "{" + ", ".join(parts) + "}"


# ---------------------------------------------------------------------------------------------------------------
# Decoding and per-entry validation


def _parse_json_object(raw: Any, label: str) -> dict[str, Any]:
    if isinstance(raw, Mapping):
        return dict(raw)
    if isinstance(raw, str):
        text = raw.strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.DOTALL).strip()
        try:
            parsed: Any = json.loads(text)
        except json.JSONDecodeError as e:
            raise laceleaf.LaceleafError("invalid_result", f"extractor {label!r} returned invalid JSON: {e}") from None
        if isinstance(parsed, dict):
            return parsed
        raise laceleaf.LaceleafError("invalid_result", f"extractor {label!r} must return a JSON object")
    raise laceleaf.LaceleafError("invalid_result", f"extractor {label!r} must return a dict or JSON string")


def _parse_bbox(raw: Any) -> Box | None:
    if isinstance(raw, Mapping) and all(k in raw for k in ("x0", "y0", "x1", "y1")):
        vals = [raw["x0"], raw["y0"], raw["x1"], raw["y1"]]
    elif isinstance(raw, (list, tuple)) and len(raw) == 4:
        vals = list(raw)
    else:
        return None
    if any(type(v) not in (int, float) for v in vals):
        return None
    try:
        x0, y0, x1, y1 = (float(v) for v in vals)
    except (OverflowError, TypeError, ValueError):
        return None
    if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
        return None
    return (x0, y0, x1, y1)


@dataclass(frozen=True, slots=True)
class _PageRule:
    """Which `page` values an entry may name: `pages` (None: any), `required`, and whether 0 means "no page"
    (rows without a page column in a paged group)."""

    pages: frozenset[int] | None
    required: bool
    hint: str = "a page from the input"
    allow_zero: bool = False


def _confidence(raw: Any) -> float | None:
    """A confidence in [0, 1], or None. The range is checked before any float conversion (a huge int overflows)."""
    if type(raw) is int:
        return float(raw) if raw in (0, 1) else None
    if type(raw) is float and math.isfinite(raw) and 0.0 <= raw <= 1.0:
        return raw
    return None


def _groups(parsed: Mapping[str, Any], spec: EvidenceSpec, issues: Issues) -> list[tuple[str, list[Mapping[str, Any]]]]:
    if spec.multi:
        if "items" not in parsed:
            issues.fail("items", "Field required (expected a JSON object with an 'items' array)")
            return []
        raw_items = parsed["items"]
        if not isinstance(raw_items, list):
            issues.fail("items", f"expected a JSON array of item objects, got {type(raw_items).__name__}")
            return []
        found_lists: list[tuple[str, Any]] = []
        for idx, item in enumerate(raw_items):
            if not isinstance(item, Mapping):
                issues.fail(f"items[{idx}]", f"expected a JSON object, got {type(item).__name__}")
                found_lists.append((f"items[{idx}].found", []))
                continue
            found_lists.append((f"items[{idx}].found", item.get("found")))
    else:
        found_lists = [("found", parsed.get("found"))]
    groups: list[tuple[str, list[Mapping[str, Any]]]] = []
    for path, found in found_lists:
        if not isinstance(found, list):
            issues.fail(path, f"expected a JSON array of entries, got {type(found).__name__}")
            groups.append((path, []))
            continue
        entries: list[Mapping[str, Any]] = []
        for idx, entry in enumerate(found):
            if isinstance(entry, Mapping):
                entries.append(entry)
            else:
                issues.fail(f"{path}[{idx}]", f"expected a JSON object, got {type(entry).__name__}")
                entries.append({})
        groups.append((path, entries))
    return groups


def _decode(
    parsed: Mapping[str, Any], spec: EvidenceSpec, shape: Shape, rule: _PageRule | None,
) -> tuple[list[list[Evidence]], list[int], Issues]:
    issues = Issues()
    out: list[list[Evidence]] = []
    wire_counts: list[int] = []
    for gi, (path, entries) in enumerate(_groups(parsed, spec, issues)):
        issues.group = gi
        wire_counts.append(len(entries))
        group: list[Evidence] = []
        for kept in spec.decode(entries, path, issues):
            entry = entries[kept.index]
            epath = f"{path}[{kept.index}]"
            if spec.grounded:
                raw_quote = entry.get("quote")
                quote = raw_quote.strip() if isinstance(raw_quote, str) and raw_quote.strip() else None
                raw_page = entry.get("page")
                raw_bbox = entry.get("bbox") if shape.bbox else None   # a box is ignored where the input has none
                page = _row_page(raw_page)
                problems: list[str] = []
                if (
                    rule is not None
                    and not (rule.allow_zero and (raw_page is None or (type(raw_page) is int and raw_page == 0)))
                    and (rule.required or raw_page is not None)
                    and (type(raw_page) is not int or (rule.pages is not None and raw_page not in rule.pages))
                ):
                    problems.append(f"supply {rule.hint}; got {raw_page!r}")
                    issues.repair(f"{epath}.page", problems[-1], kept.label)
                    page = None
                bbox = _parse_bbox(raw_bbox)
                if raw_bbox is not None and raw_bbox != [] and bbox is None:
                    problems.append(f"bbox must be a nonempty normalized box [x0, y0, x1, y1] within the page, or []; got {raw_bbox!r}")
                    issues.repair(f"{epath}.bbox", "supply a nonempty normalized box [x0, y0, x1, y1] within the page, or []",
                                  kept.label)
            else:
                quote = None
                raw_page = None
                raw_bbox = None
                page = None
                bbox = None
                problems = []
            reasoning = entry.get("reasoning") if spec.reasoning else None
            group.append(Evidence(
                label=kept.label,
                data=kept.data,
                quote=quote,
                page=page,
                bbox=None if problems else bbox,
                reasoning=reasoning.strip() or None if isinstance(reasoning, str) else None,
                confidence=_confidence(entry.get("confidence")) if spec.confidence else None,
                problem="; ".join(problems) or None,
                raw_page=raw_page,
                raw_bbox=raw_bbox,
                value_error=kept.error,
                before_context=kept.before_context,
                after_context=kept.after_context,
            ))
        out.append(group)
    return out, wire_counts, issues


# ---------------------------------------------------------------------------------------------------------------
# The call, retry and repair loop


def _stringify_raw_output(raw: Any) -> str:
    if isinstance(raw, str):
        return raw
    try:
        return json.dumps(raw, ensure_ascii=False, default=str)
    except TypeError:
        return repr(raw)


def _json_error_feedback(error_msg: str, *, multi: bool) -> str:
    expected = 'a single valid JSON object {"items": [...]}' if multi else 'a single valid JSON object {"found": [...]}'
    return (
        f"Your previous response could not be parsed as a valid JSON object: {error_msg}\n"
        f"Return {expected} matching the target schema."
    )


def _validation_error_feedback(formatted: str, *, multi: bool, many_rows: bool = False) -> str:
    if multi:
        return (
            "Your previous response failed schema validation:\n"
            f"{formatted}\n"
            "Fix the listed items and entries and return the complete list again: every item, in the same "
            'order, as a valid JSON object {"items": [...]} matching the target schema.'
        )
    if many_rows:
        return (
            "Your previous response failed schema validation:\n"
            f"{formatted}\n"
            "Fix the listed entries and return the complete list again: every entry, in the same order, "
            'as a valid JSON object {"found": [...]} matching the target schema.'
        )
    return (
        "Your previous response failed schema validation:\n"
        f"{formatted}\n"
        "Fix only the listed entries, keep the valid ones as they were, and return a valid JSON object "
        "matching the target schema."
    )


def _append_feedback_to_user_content(
    base_user_content: str | list[dict[str, Any]],
    retry_turns: Sequence[tuple[str, str]],
) -> str | list[dict[str, Any]]:
    if not retry_turns:
        return base_user_content
    suffix = "\n\n".join(
        f"Previous response:\n{prev_out}\n\nCorrection required:\n{feedback}" for prev_out, feedback in retry_turns
    )
    if isinstance(base_user_content, str):
        return f"{base_user_content}\n\n{suffix}"
    return [*base_user_content, {"type": "text", "text": suffix}]


def _merge_repair(
    state: list[list[Evidence]],
    pending: Sequence[tuple[int, str | None, str]],
    groups: list[list[Evidence]],
    soft: Sequence[tuple[int, str | None, str]],
) -> tuple[list[list[Evidence]], list[tuple[int, str | None, str]]]:
    """Fold a repair reply into a single-item result: only the labels the repair asked about are filled or
    replaced; an issue without a label lets the reply fill labels the item does not have. Returns the result
    and the issues still open."""
    merged: list[list[Evidence]] = []
    still: list[tuple[int, str | None, str]] = []
    for gi, old in enumerate(state):
        asked = {label for g, label, _line in pending if g == gi}
        if not asked:
            merged.append(old)
            continue
        by_label: dict[str | None, Evidence] = {ev.label: ev for ev in old}
        taken: set[str | None] = set()
        for ev in groups[gi] if gi < len(groups) else []:
            if ev.label in asked or (None in asked and ev.label not in by_label):
                by_label[ev.label] = ev
                taken.add(ev.label)
        still.extend(i for i in soft if i[0] == gi and (i[1] in taken or (i[1] is None and None in asked)))
        still.extend(i for i in pending if i[0] == gi and i[1] is not None and i[1] not in taken)
        merged.append(list(by_label.values()))
    return merged, still


def _absorb(
    decoded: tuple[list[list[Evidence]], list[int], Issues],
    state: list[list[Evidence]] | None,
    wire_counts: list[int] | None,
    pending: list[tuple[int, str | None, str]],
    *,
    last: bool,
    multi: bool,
    many_rows: bool = False,
) -> tuple[list[list[Evidence]] | None, list[int] | None, list[tuple[int, str | None, str]], str]:
    """Take one decoded reply into the result: the first usable reply becomes it. A later reply replaces it
    whole with `multi` when it has the same number of items (items have no identity to merge by), or with
    `many_rows` when its raw `found` wire list has the same entry count and every wire entry decoded without
    being dropped, and is otherwise merged as a repair of the one item. A reply with a malformed envelope, or
    a list reply of another length or with dropped entries, leaves the result as it was. Returns the result
    (None until a reply is usable), its per-group raw wire entry counts, the open issues, and their feedback
    text."""
    groups, counts, issues = decoded
    if state is None and issues.hard:
        if last:
            raise laceleaf.LaceleafError("invalid_result", f"extracted values failed schema validation:\n{issues.format()}")
        return None, None, [], issues.format()
    # A multi or many_rows repair is a full re-ask: a complete reply replaces the whole list.
    if state is None or (multi and not issues.hard and len(groups) == len(state)):
        state, wire_counts, pending = groups, counts, list(issues.soft)
    elif many_rows and not multi and not issues.hard:
        if (
            wire_counts is not None
            and len(groups) == 1
            and len(state) == 1
            and len(counts) == 1
            and len(wire_counts) == 1
            and counts[0] == wire_counts[0]
            and len(groups[0]) == counts[0]
        ):
            state, wire_counts, pending = groups, counts, list(issues.soft)
    elif not multi and not issues.hard:
        state, pending = _merge_repair(state, pending, groups, issues.soft)
    return state, wire_counts, pending, _format_lines(line for _g, _l, line in pending)


def call_with_repair(
    spec: EvidenceSpec,
    cfg: CallConfig,
    user_content: str | list[dict[str, Any]],
    shape: Shape,
    rule: _PageRule | None = None,
) -> list[list[Evidence]]:
    """Call the engine, decode and validate each entry, and repair up to `cfg.retries` times.

    Unparseable JSON and a malformed envelope raise `invalid_result` once the retries are spent. A bad page
    or box, a value that fails validation, and anything else the tool only `repair`s, is kept after the last
    retry: the entry is marked with its `problem` or `value_error` and its siblings are unaffected.

    Once a response decodes without a malformed envelope, it is the result. For one item, a repair reply only
    fills or replaces the labels the repair asked about and everything else stays as it was; with `multi`, a
    usable repair reply with the same number of items replaces every item; with `many_rows`, a usable repair
    reply with the same raw `found` entry count and no dropped entries replaces the list. A repair reply that
    cannot be used at all leaves the result unchanged.
    """
    system_prompt = spec.system_prompt(shape)
    if spec.grounded and rule is not None and rule.required and shape.page:
        system_prompt += " For every entry, report the page number from the supplied document."
    options: dict[str, Any] = {
        "model": cfg.model,
        "api_base": cfg.api_base,
        "api_key": cfg.api_key,
        "input_mode": str(cfg.input_mode),
        "max_tokens": cfg.max_tokens,
        **cfg.engine_options,
    }
    if "response_format" in cfg.entry.options:
        options["response_format"] = response_format(spec, shape)
    base_kwargs = {k: v for k, v in options.items() if k in cfg.entry.options and v is not None}
    accepts_messages = "messages" in cfg.entry.options
    label = cfg.model if cfg.entry.name == "litellm" and cfg.model else cfg.entry.name

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]
    retry_turns: list[tuple[str, str]] = []
    state: list[list[Evidence]] | None = None
    wire_counts: list[int] | None = None
    pending: list[tuple[int, str | None, str]] = []
    for attempt in range(cfg.retries + 1):
        call_kwargs = dict(base_kwargs)
        if accepts_messages:
            call_kwargs["messages"] = list(messages)
        raw = cfg.entry.fn(system_prompt, _append_feedback_to_user_content(user_content, retry_turns), **call_kwargs)
        prev_output = _stringify_raw_output(raw)
        try:
            parsed = _parse_json_object(raw, label)
        except laceleaf.LaceleafError as e:
            if attempt >= cfg.retries:
                if state is not None:
                    return state
                raise
            feedback = _json_error_feedback(str(e), multi=spec.multi)
        else:
            state, wire_counts, pending, open_issues = _absorb(
                _decode(parsed, spec, shape, rule), state, wire_counts, pending,
                last=attempt >= cfg.retries, multi=spec.multi, many_rows=spec.many_rows,
            )
            if state is not None and (not pending or attempt >= cfg.retries):
                return state
            feedback = _validation_error_feedback(open_issues, multi=spec.multi, many_rows=spec.many_rows)
        messages.append({"role": "assistant", "content": prev_output})
        messages.append({"role": "user", "content": feedback})
        retry_turns.append((prev_output, feedback))
    raise AssertionError("unreachable")  # pragma: no cover


# ---------------------------------------------------------------------------------------------------------------
# Grounding


_NUMBER_QUOTE = re.compile(r"[+-]?[$€£¥]?\d+(?:[.,]\d+)*")


def _number_quote_spans(text: str, quote: str) -> list[tuple[int, int]]:
    """Allow an omitted currency sign, but do not cut through digits or decimal/group separators."""
    pattern = rf"(?<!\d)(?<!\d[.,]){re.escape(quote)}(?!\d|[.,]\d)"
    return [match.span() for match in re.finditer(pattern, text)]


def _find_extract_spans(text: str, quote: str) -> list[tuple[int, int]]:
    """Find raw spans for `quote` in `text`: case-sensitive (exact -> normalized -> hyphen-joined), then case-insensitive."""
    if _NUMBER_QUOTE.fullmatch(quote):
        return _number_quote_spans(text, quote)
    spans = find_quote_spans(text, quote, case_sensitive=True)
    if spans:
        return spans
    return find_quote_spans(text, quote, case_sensitive=False)


def _scalar(spec: EvidenceSpec, ev: Evidence) -> str | None:
    if spec.tool == "extract" and type(ev.data) in (str, int, float):
        return str(ev.data).strip() or None
    return None


def _value_spans(text: str, value: str) -> list[tuple[int, int]]:
    """Match whole values on the original text so quote edges cannot split words or numbers."""
    spans = _find_extract_spans(text, value)
    if _NUMBER_QUOTE.fullmatch(value):
        return spans
    return [
        (i, j) for i, j in spans
        if not (i and text[i - 1].isalnum() and text[i].isalnum())
        and not (j < len(text) and text[j - 1].isalnum() and text[j].isalnum())
    ]


def _tighten(text: str, span: tuple[int, int], value: str | None) -> tuple[int, int]:
    """Keep the located quote unless exactly one whole value occurs inside it."""
    start, end = span
    if not value or text[start:end] == value:
        return span
    matches = [(i, j) for i, j in _value_spans(text, value) if start <= i and j <= end]
    return matches[0] if len(matches) == 1 else span


def _unique_span(text: str, quote: str, value: str | None = None, miss: dict[str, Any] | None = None) -> tuple[int, int] | None:
    spans = _find_extract_spans(text, quote)
    if not spans and value and value != quote:
        spans = _value_spans(text, value)
    if len(spans) > 1 and miss is not None:
        miss["grounding_reason"] = "ambiguous"
    return _tighten(text, spans[0], value) if len(spans) == 1 else None


def _find_all_normalized_spans(text: str, quote: str) -> list[tuple[int, int]]:
    """Return all raw `(start, end)` spans in `text` matching `quote` across hyphen-kept and hyphen-joined forms."""
    if _NUMBER_QUOTE.fullmatch(quote):
        return _number_quote_spans(text, quote)
    if not text or not quote or not quote.strip():
        return []
    seen: set[tuple[int, int]] = set()
    spans: list[tuple[int, int]] = []
    for join_line in (False, True):
        for span in find_normalized_spans(text, quote, join_line_hyphens=join_line, case_sensitive=False):
            if span not in seen:
                seen.add(span)
                spans.append(span)
    if not spans:
        return _find_extract_spans(text, quote)
    spans.sort()
    return spans


def _norm_context(text: str) -> str:
    if not text or not text.strip():
        return ""
    norm, _, _ = _normalize_with_map(text, join_line_hyphens=True, case_sensitive=False)
    return norm.strip()


def _common_affix_len(a: str, b: str, *, suffix: bool) -> int:
    limit = min(len(a), len(b))
    matched = 0
    if suffix:
        while matched < limit and a[len(a) - 1 - matched] == b[len(b) - 1 - matched]:
            matched += 1
    else:
        while matched < limit and a[matched] == b[matched]:
            matched += 1
    return matched


def _ordered_token_matches(ctx_seq: Sequence[str], near_seq: Sequence[str]) -> int:
    wi = 0
    for matched, tok in enumerate(ctx_seq):
        while wi < len(near_seq) and near_seq[wi] != tok:
            wi += 1
        if wi >= len(near_seq):
            return matched
        wi += 1
    return len(ctx_seq)


def _side_context_score(window_norm: str, ctx_norm: str, *, is_before: bool) -> tuple[int, int, int, int]:
    """Score normalized adjacency between `window_norm` and `ctx_norm`."""
    if not ctx_norm or not window_norm:
        return (0, 0, 0, 0)
    exact = 1 if (window_norm.endswith(ctx_norm) if is_before else window_norm.startswith(ctx_norm)) else 0
    boundary_chars = _common_affix_len(window_norm, ctx_norm, suffix=is_before)
    ctx_tokens = word_re().findall(ctx_norm)
    win_tokens = word_re().findall(window_norm)
    if not ctx_tokens or not win_tokens:
        return (exact, 0, 0, boundary_chars)
    ctx_seq = list(reversed(ctx_tokens)) if is_before else ctx_tokens
    win_seq = list(reversed(win_tokens)) if is_before else win_tokens
    contiguous = 0
    limit = min(len(ctx_seq), len(win_seq))
    while contiguous < limit and win_seq[contiguous] == ctx_seq[contiguous]:
        contiguous += 1
    ordered = _ordered_token_matches(ctx_seq, win_seq[: len(ctx_seq) + 4])
    return (exact, contiguous, ordered, boundary_chars)


def _disambiguate_spans[T](
    candidates: Sequence[tuple[str, int, int, T]],
    before_context: str,
    after_context: str,
    *,
    quote: str,
    miss: dict[str, Any],
) -> T | None:
    """Pick the unique matching span among normalized candidates using `before_context` and `after_context`."""
    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates[0][3]
    norm_before = _norm_context(before_context)
    norm_after = _norm_context(after_context)
    if not norm_before and not norm_after:
        exact_case = [payload for text, s, e, payload in candidates if text[s:e] == quote]
        if len(exact_case) == 1:
            return exact_case[0]
        miss["grounding_reason"] = "ambiguous"
        return None
    before_win = max(len(before_context) * 2 + 48, 120)
    after_win = max(len(after_context) * 2 + 48, 120)
    scored: list[tuple[tuple[int, int, int, int], T]] = []
    for text, start, end, payload in candidates:
        win_before = _norm_context(text[max(0, start - before_win) : start]) if norm_before else ""
        win_after = _norm_context(text[end : min(len(text), end + after_win)]) if norm_after else ""
        sb = _side_context_score(win_before, norm_before, is_before=True)
        sa = _side_context_score(win_after, norm_after, is_before=False)
        scored.append(((sb[0] + sa[0], sb[1] + sa[1], sb[2] + sa[2], sb[3] + sa[3]), payload))
    scored.sort(key=lambda item: item[0], reverse=True)
    best_score, best_payload = scored[0]
    if best_score == (0, 0, 0, 0) or (len(scored) > 1 and scored[1][0] == best_score):
        miss["grounding_reason"] = "ambiguous"
        return None
    return best_payload


def _select_span(
    text: str,
    quote: str,
    before_context: str | None = None,
    after_context: str | None = None,
    *, value: str | None = None, miss: dict[str, Any],
) -> tuple[int, int] | None:
    """Return `(start, end)` in `text` via unique match, disambiguating repeated occurrences when context is given."""
    if before_context is None and after_context is None:
        return _unique_span(text, quote, value, miss)
    spans = _find_all_normalized_spans(text, quote)
    return _disambiguate_spans(
        [(text, s, e, (s, e)) for s, e in spans],
        before_context or "",
        after_context or "",
        quote=quote, miss=miss,
    )


def _select_ocr_match(
    prepared: PreparedOcrLines,
    quote: str,
    before_context: str | None = None,
    after_context: str | None = None,
    *, miss: dict[str, Any],
) -> tuple[tuple[laceleaf.Box, ...], tuple[int, int] | None, str] | None:
    """Return `(line_boxes, ocr_span_or_none, matched_text)` for `quote` on `prepared` OCR lines."""
    if _NUMBER_QUOTE.fullmatch(quote):
        ocr_spans = _number_quote_spans(prepared.joined, quote)
    else:
        if before_context is None and after_context is None:
            groups = match_prepared_ocr_line_groups(prepared, quote.strip(), match_case=False)
            if len(groups) > 1:
                miss["grounding_reason"] = "ambiguous"
            return (groups[0], None, quote) if len(groups) == 1 and groups[0] else None
        seen: set[tuple[int, int]] = set()
        ocr_spans = []
        for join_line in (False, True):
            for span in prepared.find_spans(quote, join_line_hyphens=join_line, case_sensitive=False):
                if span not in seen:
                    seen.add(span)
                    ocr_spans.append(span)
        ocr_spans.sort()
    chosen = _disambiguate_spans(
        [(prepared.joined, s, e, (s, e)) for s, e in ocr_spans],
        before_context or "",
        after_context or "",
        quote=quote, miss=miss,
    )
    if chosen is None:
        return None
    line_groups = span_line_indices(prepared.texts, [chosen])
    line_indices = line_groups[0] if line_groups else ()
    boxes = tuple(box for idx in line_indices if (box := prepared.parsed[idx][1]) is not None)
    if not boxes:
        return None
    return boxes, chosen, prepared.joined[chosen[0] : chosen[1]]


def _extra_meta(spec: EvidenceSpec, ev: Evidence) -> dict[str, Any]:
    extra: dict[str, Any] = {}
    if spec.reasoning:
        extra["reasoning"] = ev.reasoning
    if spec.confidence:
        extra["confidence"] = ev.confidence
    if ev.value_error is not None:
        extra["value_error"] = ev.value_error
        if ev.quote:
            extra["attempted_quote"] = ev.quote
    return extra


def _carries_meta(extra: Mapping[str, Any]) -> bool:
    """Whether an entry has something worth a citation even without a located quote."""
    return any(v is not None for v in extra.values())


def _ungrounded_cites(
    spec: EvidenceSpec,
    ev: Evidence,
    unit: laceleaf.File | laceleaf.Page | laceleaf.Region | laceleaf.Row | None,
) -> list[laceleaf.Citation]:
    """Ungrounded mode never emits citations so generated values never appear as located evidence."""
    return []


def _unresolved_meta(ev: Evidence, grounding: str) -> dict[str, Any]:
    return {"grounding": grounding, "attempted_quote": ev.quote, "attempted_page": ev.raw_page,
            "model_bbox": ev.raw_bbox, "location_error": ev.problem}


def _context_row_cite(
    rows_and_fields: Sequence[tuple[laceleaf.Row, Sequence[str]]],
    quote: str,
    before_context: str,
    after_context: str,
    *,
    miss: dict[str, Any],
    label: str | None = None,
    meta: Mapping[str, Any] | None = None,
) -> laceleaf.Citation | None:
    candidates: list[tuple[str, int, int, tuple[laceleaf.Row, str, int, int]]] = []
    for row, fields in rows_and_fields:
        for col in fields:
            text = row.get(col)
            if not isinstance(text, str) or not text:
                continue
            for s, e in _find_all_normalized_spans(text, quote):
                candidates.append((text, s, e, (row, col, s, e)))
    chosen = _disambiguate_spans(candidates, before_context, after_context, quote=quote, miss=miss)
    if chosen is None:
        return None
    row, col, start, end = chosen
    return row.cite(row[col][start:end], field=col, start=start, end=end, label=label, meta=meta)


def _unique_row_cite(
    rows_and_fields: Sequence[tuple[laceleaf.Row, Sequence[str]]],
    quote: str | None,
    *,
    miss: dict[str, Any],
    value: str | None = None,
    label: str | None = None,
    meta: Mapping[str, Any] | None = None,
    before_context: str | None = None,
    after_context: str | None = None,
) -> laceleaf.Citation | None:
    if not quote:
        return None
    if before_context is not None or after_context is not None:
        return _context_row_cite(
            rows_and_fields, quote, before_context or "", after_context or "", label=label, meta=meta, miss=miss
        )
    # Exhaust the quote search across all eligible columns before trying the value.
    for needle, find in ((quote, _find_extract_spans), (value, _value_spans)):
        if not needle:
            continue
        hit = None
        for row, fields in rows_and_fields:
            for col in fields:
                text = row.get(col)
                if isinstance(text, str):
                    for span in find(text, needle):
                        if hit is not None:
                            miss["grounding_reason"] = "ambiguous"
                            return None
                        hit = row, col, span
        if hit is not None:
            row, col, span = hit
            start, end = _tighten(row[col], span, value)
            return row.cite(row[col][start:end], field=col, start=start, end=end, label=label, meta=meta)
    return None


def _load_relation_pages(unit: laceleaf.File | laceleaf.Page, source: Any) -> dict[int, dict[str, Any]]:
    if source is None:
        return {}
    if source in unit.using:
        return {int(r["page"]): dict(r) for r in unit.using[source] if "page" in r}
    if source in unit.reference:
        rel = unit.reference[source]
        cols = list(rel.columns)
        if "file" not in cols or "page" not in cols:
            return {}
        escaped = unit.file.replace("'", "''")
        query = f"file = '{escaped}'" + (f" AND page = {unit.number}" if isinstance(unit, laceleaf.Page) else "")
        return {int(d["page"]): d for raw in rel.filter(query).fetchall() if (d := dict(zip(cols, raw, strict=True)))}
    return {}


class _PdfGroundingCache:
    """Parsed OCR lines for one PDF unit, and one-open batch reads of the PDF pages it grounds against."""

    __slots__ = ("_unit", "_pages_by_num", "_prepared_ocr", "_source")

    def __init__(
        self, unit: laceleaf.File | laceleaf.Page, pages_by_num: Mapping[int, Mapping[str, Any]], source: Any = None,
    ) -> None:
        self._unit = unit
        self._pages_by_num = pages_by_num
        self._source = source
        self._prepared_ocr: dict[int, PreparedOcrLines | None] = {}

    def _page_count(self) -> int:
        unit = self._unit
        return unit.page_count if isinstance(unit, laceleaf.Page) else int(unit.page_count or 0)

    def prewarm_pages(self, page_nums: Sequence[int]) -> None:
        """Put the text and size of `page_nums` in the byte-facts cache, opening the PDF once for those missing."""
        path, count = self._unit.path, self._page_count()
        pages = [p for p in dict.fromkeys(page_nums) if type(p) is int and 1 <= p <= count]
        texts: dict[int, str] = {}
        sizes: dict[int, tuple[float, float]] = {}

        def load(i: int, kind: str) -> object:
            if pages[i] not in texts:
                rest = pages[i:]
                got_texts, got_sizes = pdf_pages_text_and_sizes(ensure(path), rest, text_pages=rest, size_pages=rest)
                texts.update(got_texts)
                sizes.update(got_sizes)
            return texts[pages[i]] if kind == "text" else sizes[pages[i]]

        for i, pnum in enumerate(pages):
            for kind in ("text", "size"):
                blob_fact(path, pnum, kind, functools.partial(load, i, kind))

    def page_text(self, pnum: int) -> str:
        return self._unit.text() if isinstance(self._unit, laceleaf.Page) else self._unit.text(pnum)

    def page_size(self, pnum: int) -> tuple[float, float] | None:
        return page_size(self._unit.path, pnum) if self._page_count() else None

    def prepared_ocr(self, pnum: int) -> PreparedOcrLines | None:
        if pnum not in self._prepared_ocr:
            raw_lines = (self._pages_by_num.get(pnum) or {}).get("lines")
            lines = [item for item in raw_lines if isinstance(item, Mapping)] if isinstance(raw_lines, list) else []
            self._prepared_ocr[pnum] = prepare_ocr_lines(lines, pnum) if lines else None
        return self._prepared_ocr[pnum]

    def boxless_ocr_row(self, pnum: int) -> laceleaf.Row | None:
        """The source row for page `pnum` when it has text but no line boxes (an OCR engine without geometry)."""
        if self.prepared_ocr(pnum) is not None:
            return None
        page = self._unit.page(pnum) if isinstance(self._unit, laceleaf.File) else self._unit
        return _boxless_ocr_row(self._unit, self._source, self._pages_by_num.get(pnum), page.ref)


def _boxless_ocr_row(
    unit: laceleaf.File | laceleaf.Page, source: Any, rec: Mapping[str, Any] | None, read_from: str,
) -> laceleaf.Row | None:
    """`rec`, a declared `source` row read from the unit `read_from` (such as an OCR row of that page) with text and
    no line boxes, as a citable `Row`; None when it is not one."""
    if source is None or rec is None or rec.get("lines") or not isinstance(rec.get("unit_ref"), str):
        return None
    if rec.get("input_unit_ref") != read_from:
        return None
    if not isinstance(rec.get("text"), str) or not rec["text"].strip() or source not in unit.reference:
        return None
    try:
        return unit.reference_row(source, rec["unit_ref"])
    except (KeyError, laceleaf.LaceleafError):
        return None


def _cite_ocr_text(
    row: laceleaf.Row | None,
    quote: str,
    before_context: str | None,
    after_context: str | None,
    *,
    miss: dict[str, Any],
    value: str | None = None,
    label: str | None,
    meta: Mapping[str, Any],
) -> list[laceleaf.Citation] | None:
    """`quote` cited in the text of an OCR row that has no line boxes; its citation carries no highlight boxes."""
    if row is None:
        return None
    text = row["text"]
    span = _select_span(text, quote, before_context, after_context, value=value, miss=miss)
    if span is None:
        return None
    start, end = span
    return [row.cite(text[start:end], field="text", start=start, end=end, label=label,
                     meta={**meta, "grounding": "ocr_match"})]


def _cite_on_page(
    unit: laceleaf.File | laceleaf.Page,
    quote: str | None,
    page: int,
    *,
    span: tuple[int, int] | None = None,
    bbox: Box | None = None,
    label: str | None,
    meta: dict[str, Any],
    cache: _PdfGroundingCache | None = None,
) -> laceleaf.Citation:
    kw: dict[str, Any] = {"label": label, "meta": meta}
    if isinstance(unit, laceleaf.File):
        kw["page"] = page
    if bbox is not None:
        if (
            cache is not None
            and (size := cache.page_size(page)) is not None
            and isinstance(bbox, (tuple, list))
            and len(bbox) == 4
        ):
            msg = "bbox coordinates must be finite real numbers in [0, 1]"
            x0, y0, x1, y1 = (_parse_finite_float(v, msg) for v in bbox)
            if isinstance(unit, laceleaf.Page) and page == unit.number:
                return unit.cite(
                    quote,
                    location=laceleaf.Box(x0, y0, x1, y1, page=unit.number, width=float(size[0]), height=float(size[1])),
                    label=label,
                    meta=meta,
                )
            if (
                isinstance(unit, laceleaf.File)
                and unit.page_count is not None
                and type(page) is int
                and 1 <= page <= unit.page_count
            ):
                return unit.cite(
                    quote,
                    location=laceleaf.Box(x0, y0, x1, y1, page=page, width=float(size[0]), height=float(size[1])),
                    label=label,
                    meta=meta,
                )
        return unit.cite(quote, bbox=bbox, **kw)
    if span is not None:
        return unit.cite(quote, start=span[0], end=span[1], **kw)
    return unit.cite(None, **kw)


def _cite_pdf_unit(  # noqa: PLR0913
    unit: laceleaf.File | laceleaf.Page,
    name: str | None,
    quote: str | None,
    pref_page: int | None,
    model_box: Box | None,
    *,
    value: str | None = None,
    cache: _PdfGroundingCache,
    attachment_page: int | None = None,
    extra: Mapping[str, Any] | None = None,
    before_context: str | None = None,
    after_context: str | None = None,
) -> list[laceleaf.Citation]:
    """Ground one entry on its named page: a valid model box, then a unique text match, then a unique run of
    OCR lines (one citation per line), then the page itself with the attempted quote. Never another page."""
    page = unit.number if isinstance(unit, laceleaf.Page) else pref_page
    carries = _carries_meta(extra or {})
    if page is None:   # no page to search: keep only what the entry carries
        return [unit.cite(location=laceleaf.WholeFile(), label=name,
                          meta={**(extra or {}), "grounding": "unit", "attempted_quote": quote})] if carries else []
    miss: dict[str, Any] = {}
    reported: dict[str, Any] = {"model_page": pref_page, **(extra or {})}
    if attachment_page is not None:
        reported["attachment_page"] = attachment_page
    if model_box is not None:
        return [_cite_on_page(unit, quote, page, bbox=model_box, label=name,
                              meta={**reported, "grounding": "model_bbox"}, cache=cache)]
    if quote:
        embedded = cache.page_text(page)
        span = _select_span(embedded, quote, before_context, after_context, value=value, miss=miss) if embedded else None
        if span is not None:
            start, end = span
            return [_cite_on_page(unit, embedded[start:end], page, span=(start, end), label=name,
                                  meta={**reported, "grounding": "text_match"}, cache=cache)]
        prepared = cache.prepared_ocr(page)
        ocr_hit = _select_ocr_match(prepared, quote, before_context, after_context, miss=miss) if prepared else None
        if ocr_hit is not None:
            boxes, ocr_span, matched_text = ocr_hit
            ocr_meta: dict[str, Any] = {**reported, "grounding": "ocr_match"}
            if ocr_span is not None:
                ocr_meta["ocr_span"] = [ocr_span[0], ocr_span[1]]
            return [_cite_on_page(unit, matched_text, page, bbox=box.rect, label=name,
                                  meta=ocr_meta, cache=cache)
                    for box in boxes]
    boxless = (_cite_ocr_text(cache.boxless_ocr_row(page), quote, before_context, after_context,
                              value=value, miss=miss, label=name, meta=reported) if quote else None)
    if boxless is not None or (not quote and pref_page is None and not carries):
        return boxless or []
    target = unit.page(page) if isinstance(unit, laceleaf.File) else unit
    return [target.cite(location=laceleaf.WholeFile(), label=name, meta={
        **reported, **miss, "grounding": "page" if pref_page is not None else "unit", "attempted_quote": quote,
    })]


# ---------------------------------------------------------------------------------------------------------------
# Input dispatch and attachments


def _encode_page_png_uri(path: str, page_num: int, dpi: int, store: Any) -> str:
    root: Path | None = getattr(store, "root", None)
    if root is not None:   # renders are cached in the store's scratch space: a snapshot handle's is its own
        png_bytes = render_pdf_page_png(root, path, page_num, dpi, cache=getattr(store, "scratch", None)).read_bytes()
    else:
        buf = io.BytesIO()
        render_pdf_page_image(path, page_num, dpi).save(buf, format="PNG")
        png_bytes = buf.getvalue()
    return f"data:image/png;base64,{base64.b64encode(png_bytes).decode('ascii')}"


def _pdf_attachment(filename: str, content: bytes) -> list[dict[str, Any]]:
    encoded = base64.b64encode(content).decode("ascii")
    return [{"type": "file", "file": {"filename": filename, "file_data": f"data:application/pdf;base64,{encoded}"}}]


def _build_pdf_content(
    unit: laceleaf.File | laceleaf.Page,
    input_mode: str,
    pages_by_num: Mapping[int, Mapping[str, Any]],
    dpi: int,
) -> str | list[dict[str, Any]]:
    if input_mode == "text":
        return "\n\n".join(
            f"--- PAGE {p} ---\n{str(pages_by_num[p].get('text') or '').strip() or '(no extractable text)'}"
            for p in sorted(pages_by_num)
        )
    if input_mode == "pdf":
        return _pdf_attachment(unit.file, Path(ensure(unit.path)).read_bytes())
    store = getattr(unit._run, "store", None)
    page_nums = [unit.number] if isinstance(unit, laceleaf.Page) else list(range(1, int(unit.page_count or 0) + 1))
    parts: list[dict[str, Any]] = []
    for pnum in page_nums:
        parts.append({"type": "text", "text": f"Page {pnum}:"})
        parts.append({"type": "image_url", "image_url": {"url": _encode_page_png_uri(unit.path, pnum, dpi, store)}})
    return parts


def _render_template_row(row: laceleaf.Row, tpl: Template) -> tuple[str, tuple[str, ...]]:
    row_dict = dict(row.items())
    ctx: dict[str, Any] = {k: ("" if v is None else v) for k, v in row_dict.items()}
    for alias, dep in tpl.layers.items():
        if dep in row.using:
            ctx[alias] = [dict(r) for r in row.using[dep]]
        elif dep in row.reference:
            rel = row.reference[dep]
            rel_cols = list(rel.columns)
            ctx[alias] = [dict(zip(rel_cols, raw, strict=True)) for raw in rel.fetchall()]
        else:
            raise KeyError(f"template layer {alias!r} ({dep!r}) is not available on this unit")
    rendered = _compile_jinja_template(tpl.text).render(**ctx)
    cite_cols = tuple(
        v for v in tpl.variables if v not in tpl.layers and v in row_dict and isinstance(row_dict[v], str)
    )
    return rendered, cite_cols


def _row_page(value: Any) -> int | None:
    """A row's own page: a positive int, or None for anything else (0, NULL, a bool, a float, a list, a string)."""
    return value if type(value) is int and value > 0 else None


def _render_rows(rows: Sequence[laceleaf.Row], source: tuple[str, ...] | Template) -> tuple[str, list[tuple[laceleaf.Row, tuple[str, ...]]]]:
    blocks: list[str] = []
    cite_targets: list[tuple[laceleaf.Row, tuple[str, ...]]] = []
    for idx, row in enumerate(rows):
        page = _row_page(row.get("page"))
        header = (
            f"--- PAGE {page} ---"
            if page is not None
            else (
                f"--- [{float(row['t0']):.2f}s-{float(row['t1']):.2f}s] ---"
                if ("t0" in row and "t1" in row and row["t0"] is not None and row["t1"] is not None)
                else (f"--- ITEM {idx + 1} ---" if len(rows) > 1 else "")
            )
        )
        if isinstance(source, Template):
            body, cols = _render_template_row(row, source)
        else:
            missing = [c for c in source if c not in row]
            if missing:
                raise KeyError(f"source column(s) {missing!r} not found in row (available: {sorted(row.keys())})")
            body = "\n\n".join(f"{c}:\n{'' if row[c] is None else row[c]}" for c in source)
            cols = source
        blocks.append(f"{header}\n{body}" if header else body)
        cite_targets.append((row, cols))
    return "\n\n".join(blocks), cite_targets


def _finish(spec: EvidenceSpec, groups: list[list[Evidence]]) -> dict[str, Any] | list[dict[str, Any]]:
    rows = spec.fold(groups)
    return rows if (spec.multi or spec.many_rows) else rows[0]


def _run_rows(rows: Sequence[laceleaf.Row], spec: EvidenceSpec, cfg: CallConfig) -> dict[str, Any] | list[dict[str, Any]]:
    if cfg.input_mode != "text":
        raise laceleaf.LaceleafError("invalid_argument", f"row/group extraction only supports input_mode='text', not {cfg.input_mode!r}")
    if cfg.source is None and all("text" in r for r in rows):
        norm_source: tuple[str, ...] | Template = ("text",)
    elif isinstance(cfg.source, str):
        norm_source = (cfg.source,)
    elif isinstance(cfg.source, (tuple, Template)):
        norm_source = cfg.source
    else:
        raise laceleaf.LaceleafError("invalid_argument", "row/group extraction requires source= column name, list, or Template")
    user_prompt, cite_targets = _render_rows(rows, norm_source)
    row_pages = frozenset(p for r in rows if (p := _row_page(r.get("page"))) is not None)
    pageless = any(_row_page(r.get("page")) is None for r in rows)
    shape = Shape(page=any("page" in r for r in rows), bbox=False) if spec.grounded else Shape(page=False, bbox=False)
    # Pages the rows show are the only valid ones (none at all when every page is null); 0 means "no page"
    # and is valid only when some row has none.
    rule = _PageRule(row_pages, required=False, hint="a page shown in the input, or 0 for an item with no page",
                     allow_zero=pageless) if spec.grounded and shape.page else None
    groups = call_with_repair(spec, cfg, user_prompt, shape, rule)
    single = cite_targets[0][0] if len(cite_targets) == 1 else None
    for group in groups:
        for ev in group:
            ev.cites = _ground_row_evidence(spec, ev, cite_targets) if spec.grounded else _ungrounded_cites(spec, ev, single)
    return _finish(spec, groups)


def _ground_row_evidence(
    spec: EvidenceSpec, ev: Evidence, cite_targets: Sequence[tuple[laceleaf.Row, Sequence[str]]],
) -> list[laceleaf.Citation]:
    """A unique text match in the rows on the named page (or in every row when none is named), then the rows on
    the named page, then the single input row. Rows on other pages are never searched. An entry whose page is
    still invalid, or whose value failed with no quote, cites the single input row; a group of rows has no
    unit a tool can cite, so it gets none."""
    extra = _extra_meta(spec, ev)
    single = cite_targets[0][0] if len(cite_targets) == 1 else None
    if ev.problem is not None or not ev.quote:
        if single is None or (ev.problem is None and not _carries_meta(extra)):
            return []
        meta = _unresolved_meta(ev, "unit") if ev.problem is not None else {"grounding": "unit"}
        return [single.cite(location=WholeUnit(), label=ev.label, meta={**extra, **meta})]
    if type(ev.raw_page) is int and ev.raw_page == 0:   # "no page": only the rows that have none
        candidates = [(r, cols) for r, cols in cite_targets if _row_page(r.get("page")) is None]
    else:
        candidates = [(r, cols) for r, cols in cite_targets if ev.page is None or _row_page(r.get("page")) == ev.page]
    meta = {**extra, "grounding": "text_match"}
    if cite := _unique_row_cite(candidates, ev.quote, miss=extra, value=_scalar(spec, ev), label=ev.label, meta=meta,
                                before_context=ev.before_context, after_context=ev.after_context):
        return [cite]
    if ev.page is not None and candidates:
        return [row.cite(location=WholeUnit(), label=ev.label,
                         meta={**extra, "grounding": "page", "attempted_quote": ev.quote})
                for row, _cols in candidates]
    if len(cite_targets) != 1:
        return []
    return [cite_targets[0][0].cite(location=WholeUnit(), label=ev.label,
                                    meta={**extra, "grounding": "unit", "attempted_quote": ev.quote})]


def _run_text_file(unit: laceleaf.File, spec: EvidenceSpec, cfg: CallConfig) -> dict[str, Any] | list[dict[str, Any]]:
    if cfg.input_mode != "text" or cfg.source is not None:
        raise laceleaf.LaceleafError("invalid_argument", "plain-text files require input_mode='text' and source=None")
    text = unit.text()
    groups = call_with_repair(spec, cfg, text, Shape(page=False, bbox=False))
    for group in groups:
        for ev in group:
            if not spec.grounded:
                ev.cites = _ungrounded_cites(spec, ev, unit)
                continue
            extra = _extra_meta(spec, ev)
            span = _select_span(text, ev.quote, ev.before_context, ev.after_context, value=_scalar(spec, ev), miss=extra) if ev.quote else None
            if span is None:
                ev.cites = [unit.cite(label=ev.label, meta={**extra, "grounding": "unit", "attempted_quote": ev.quote})]
            else:
                start, end = span
                ev.cites = [unit.cite(text[start:end], start=start, end=end, label=ev.label,
                                      meta={**extra, "grounding": "text_match"})]
    return _finish(spec, groups)


# (unit, page in the original file, grounding cache, page in the attachment when it is a selection of pages)
type _PdfLocation = tuple[laceleaf.File | laceleaf.Page, int | None, _PdfGroundingCache, int | None]


def _ground_pdf_groups(
    spec: EvidenceSpec,
    groups: list[list[Evidence]],
    locate: Callable[[int | None], _PdfLocation],
    whole: laceleaf.File | laceleaf.Page | None,
) -> None:
    """Ground every entry of a PDF response. An entry whose page is still invalid after the repair gets one
    citation on the unit (`whole`) with no page of its own; a selection of pages has no unit a tool can cite,
    so it gets none. An entry whose box is still invalid cites its named page."""
    for group in groups:
        for ev in group:
            extra = _extra_meta(spec, ev)
            if ev.problem is not None and ev.page is None:
                ev.cites = [] if whole is None else [
                    whole.cite(location=laceleaf.WholeFile(), label=ev.label, meta={**extra, **_unresolved_meta(ev, "unit")})]
                continue
            unit, original_page, cache, attachment_page = locate(ev.page)
            if ev.problem is not None:
                page = unit.number if isinstance(unit, laceleaf.Page) else original_page
                assert page is not None
                target = unit.page(page) if isinstance(unit, laceleaf.File) else unit
                meta = {**extra, **_unresolved_meta(ev, "page")}
                if attachment_page is not None:
                    meta["attachment_page"] = attachment_page
                ev.cites = [target.cite(location=laceleaf.WholeFile(), label=ev.label, meta=meta)]
                continue
            ev.cites = _cite_pdf_unit(unit, ev.label, ev.quote, original_page, ev.bbox, cache=cache,
                                      attachment_page=attachment_page, extra=extra, value=_scalar(spec, ev),
                                      before_context=ev.before_context, after_context=ev.after_context)


def _selected_pages_content(
    pages: Sequence[laceleaf.Page], cfg: CallConfig, sources: Mapping[int, Mapping[int, Mapping[str, Any]]],
    *, grounded: bool = True,
) -> str | list[dict[str, Any]]:
    """The selected pages, numbered 1..N in selection order, as one PDF, as page texts, or as page images."""
    if cfg.input_mode == "pdf":
        payload = selected_pdf_bytes([(ensure(p.path), p.number) for p in pages])
        files = {p.file for p in pages}
        filename = PurePosixPath(pages[0].file).name if len(files) == 1 else "selected-pages.pdf"
        content = _pdf_attachment(filename, payload)
        page_map = "\n".join(f"Attachment page {i} = {p.file} page {p.number}" for i, p in enumerate(pages, 1))
        page_note = (
            "\nReport each page as its attachment page number from this list, not a number printed on the page."
            if grounded else ""
        )
        content.insert(0, {"type": "text", "text": f"This attachment holds these pages:\n{page_map}{page_note}"})
        return content
    page_map = "\n".join(f"Input page {i} = {p.file} page {p.number}" for i, p in enumerate(pages, 1))
    page_note = (
        "\nReport each page as its input page number from this list, not a number printed on the page."
        if grounded else ""
    )
    intro = f"The input holds these pages:\n{page_map}{page_note}"
    if cfg.input_mode == "text":
        def text_of(i: int, page: laceleaf.Page) -> str:
            row = sources[i].get(page.number) if cfg.source is not None else None
            raw = row.get("text") if row is not None else (None if cfg.source is not None else page.text())
            return str(raw or "").strip() or "(no extractable text)"
        return "\n\n".join([intro, *(f"--- PAGE {i} ---\n{text_of(i, p)}" for i, p in enumerate(pages, 1))])
    parts: list[dict[str, Any]] = [{"type": "text", "text": intro}]
    for i, page in enumerate(pages, 1):
        store = getattr(page._run, "store", None)
        parts.append({"type": "text", "text": f"Page {i}:"})
        parts.append({"type": "image_url", "image_url": {"url": _encode_page_png_uri(page.path, page.number, cfg.dpi, store)}})
    return parts


def _run_selected_pages(
    pages: Sequence[laceleaf.Page], spec: EvidenceSpec, cfg: CallConfig, whole: laceleaf.Page | None = None,
) -> dict[str, Any] | list[dict[str, Any]]:
    """Selected pages sent together and numbered 1..N; each entry's page maps back to its file and page."""
    sources = {i: _load_relation_pages(p, cfg.source) for i, p in enumerate(pages, 1)}
    kind = "an attachment" if cfg.input_mode == "pdf" else "an input"
    shape = Shape(page=True, bbox=cfg.input_mode != "text") if spec.grounded else Shape(page=False, bbox=False)
    rule = (
        _PageRule(frozenset(range(1, len(pages) + 1)), required=True, hint=f"{kind} page from 1 to {len(pages)}")
        if spec.grounded else None
    )
    groups = call_with_repair(spec, cfg, _selected_pages_content(pages, cfg, sources, grounded=spec.grounded),
                              shape, rule)
    if not spec.grounded:
        for group in groups:
            for ev in group:
                ev.cites = _ungrounded_cites(spec, ev, whole)
        return _finish(spec, groups)
    caches: dict[int, _PdfGroundingCache] = {}

    def locate(position: int | None) -> _PdfLocation:
        assert position is not None  # validated for every entry without a location problem
        page = pages[position - 1]
        if position not in caches:
            caches[position] = _PdfGroundingCache(page, sources[position], cfg.source)
        return page, page.number, caches[position], position

    _ground_pdf_groups(spec, groups, locate, whole)
    return _finish(spec, groups)


def _run_pdf(unit: laceleaf.File | laceleaf.Page, spec: EvidenceSpec, cfg: CallConfig) -> dict[str, Any] | list[dict[str, Any]]:
    if cfg.source is not None and not isinstance(cfg.source, (laceleaf.Relation, laceleaf.InputHandle)):
        raise laceleaf.LaceleafError(
            "invalid_argument",
            f"File/Page extraction only accepts source=None or a page-text Relation, not {cfg.source!r}",
        )
    if isinstance(unit, laceleaf.Page) and cfg.input_mode == "pdf":
        return _run_selected_pages([unit], spec, cfg, whole=unit)
    preload_cache: _PdfGroundingCache | None = None
    if cfg.source is None:
        if cfg.input_mode == "text":
            preload_cache = _PdfGroundingCache(unit, {})
            all_pages = [unit.number] if isinstance(unit, laceleaf.Page) else list(range(1, int(unit.page_count or 0) + 1))
            preload_cache.prewarm_pages(all_pages)
            pages_by_num: dict[int, dict[str, Any]] = {
                p: {"page": p, "text": preload_cache.page_text(p), "lines": []} for p in all_pages
            }
        else:
            pages_by_num = {}
    else:
        pages_by_num = _load_relation_pages(unit, cfg.source)
        if cfg.input_mode == "text" and not pages_by_num:
            raise laceleaf.LaceleafError(
                "invalid_argument",
                f"source relation {cfg.source!r} returned no matching page rows for {unit.file!r}",
            )
    if isinstance(unit, laceleaf.Page):
        read_pages = [unit.number]
    elif cfg.input_mode == "text":
        read_pages = sorted(pages_by_num)
    else:
        read_pages = list(range(1, int(unit.page_count or 0) + 1))
    valid_pages = frozenset(p for p in read_pages if 1 <= p <= (unit.page_count or 0))
    shape = Shape(page=isinstance(unit, laceleaf.File), bbox=cfg.input_mode != "text") if spec.grounded else Shape(page=False, bbox=False)
    rule = _PageRule(valid_pages, required=shape.page) if spec.grounded else None
    groups = call_with_repair(spec, cfg, _build_pdf_content(unit, cfg.input_mode, pages_by_num, cfg.dpi), shape, rule)
    if not spec.grounded:
        for group in groups:
            for ev in group:
                ev.cites = _ungrounded_cites(spec, ev, unit)
        return _finish(spec, groups)
    cache = preload_cache if preload_cache is not None else _PdfGroundingCache(unit, pages_by_num, cfg.source)
    if isinstance(unit, laceleaf.File):
        needed_pages = sorted({ev.page for group in groups for ev in group
                               if ev.page is not None and ev.problem is None and (ev.quote or ev.bbox)})
        if needed_pages:
            cache.prewarm_pages(needed_pages)
    _ground_pdf_groups(spec, groups, lambda page: (unit, page, cache, None), unit)
    return _finish(spec, groups)


def _encode_pil_png_uri(img: Any) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return f"data:image/png;base64,{base64.b64encode(buf.getvalue()).decode('ascii')}"


def _load_surface_ocr_row(unit: laceleaf.File | laceleaf.Region, source: Any) -> dict[str, Any] | None:
    """Load the upstream OCR row for a `Region` or standalone image `File`, without re-running OCR."""
    if source is None:
        return None
    target_page = unit.page if isinstance(unit, laceleaf.Region) else None
    if source in unit.using:
        return next((dict(rec) for rec in unit.using[source] if rec.get("page") == target_page), None)
    if source not in unit.reference:
        return None
    rel = unit.reference[source]
    cols = list(rel.columns)
    if "file" not in cols or (target_page is not None and "page" not in cols):
        return None
    escaped = unit.file.replace("'", "''")
    if target_page is not None:
        query = f"file = '{escaped}' AND page = {target_page}"
    elif "page" in cols:
        query = f"file = '{escaped}' AND page IS NULL"
    else:
        query = f"file = '{escaped}'"
    found = rel.filter(query).limit(1).fetchone()
    return dict(zip(cols, found, strict=True)) if found is not None else None


def _filter_region_ocr_lines(raw_lines: Any, region_box: laceleaf.Box) -> list[dict[str, Any]]:
    """Return ONLY existing OCR lines whose measured boxes lie fully inside `region_box` (verbatim, never edited)."""
    if not isinstance(raw_lines, list):
        return []
    kept: list[dict[str, Any]] = []
    for item in raw_lines:
        if not isinstance(item, Mapping):
            continue
        text = item.get("text")
        if not isinstance(text, str):
            continue
        rect = _parse_bbox(item)
        if rect is None:
            continue
        if box_fully_inside(region_box, rect, eps=OCR_CONTAINMENT_EPS):
            kept.append({"text": text, "x0": rect[0], "y0": rect[1], "x1": rect[2], "y1": rect[3]})
    return kept


def _is_image_file(unit: laceleaf.File) -> bool:
    if unit.page_count is not None and unit.page_count > 0:
        return False
    return unit.kind == "image" or Path(unit.path).suffix.lower() in IMAGE_SUFFIXES


def _surface_mode(cfg: CallConfig, what: str) -> str:
    mode = "images" if isinstance(cfg.input_mode, _AutoInputMode) else str(cfg.input_mode)
    if cfg.source is not None and not isinstance(cfg.source, (laceleaf.Relation, laceleaf.InputHandle)):
        raise laceleaf.LaceleafError(
            "invalid_argument", f"{what} extraction only accepts source=None or an OCR Relation, not {cfg.source!r}",
        )
    return mode


def _run_image_file(unit: laceleaf.File, spec: EvidenceSpec, cfg: CallConfig) -> dict[str, Any] | list[dict[str, Any]]:
    mode = _surface_mode(cfg, "image File")
    if mode == "pdf":
        raise laceleaf.LaceleafError(
            "invalid_argument", "standalone image files do not support input_mode='pdf'; use input_mode='images'",
        )
    ocr_row = _load_surface_ocr_row(unit, cfg.source) if cfg.source is not None else None
    raw_lines = (ocr_row or {}).get("lines")
    valid_lines = [dict(item) for item in raw_lines if isinstance(item, Mapping)] if isinstance(raw_lines, list) else []
    prepared_ocr = prepare_ocr_lines(valid_lines, None) if valid_lines else None
    boxless_row = _boxless_ocr_row(unit, cfg.source, ocr_row, unit.ref)
    if mode == "text":
        if cfg.source is None:
            raise laceleaf.LaceleafError(
                "invalid_argument",
                "standalone image files have no embedded text; use input_mode='images' or pass an OCR source=",
            )
        if ocr_row is None:
            raise laceleaf.LaceleafError(
                "invalid_argument", f"source relation {cfg.source!r} returned no matching row for {unit.file!r}",
            )
        user_content: str | list[dict[str, Any]] = str(ocr_row.get("text") or "").strip() or "(no extractable text)"
    else:
        parts: list[dict[str, Any]] = [{"type": "image_url", "image_url": {"url": _encode_pil_png_uri(unit.image())}}]
        if cfg.source is not None and cfg.include_text:
            verbatim = (
                "\n".join(str(ln["text"]) for ln in valid_lines if isinstance(ln.get("text"), str))
                if valid_lines
                else str((ocr_row or {}).get("text") or "")
            )
            if verbatim.strip():
                parts.append({"type": "text", "text": verbatim})
        user_content = parts
    shape = Shape(page=False, bbox=mode != "text") if spec.grounded else Shape(page=False, bbox=False)
    groups = call_with_repair(spec, replace(cfg, input_mode=mode), user_content, shape)
    for group in groups:
        for ev in group:
            ev.cites = (
                _ground_image_evidence(spec, unit, ev, prepared_ocr, boxless_row)
                if spec.grounded
                else _ungrounded_cites(spec, ev, unit)
            )
    return _finish(spec, groups)


def _ground_image_evidence(
    spec: EvidenceSpec, unit: laceleaf.File, ev: Evidence, prepared_ocr: Any, boxless_row: laceleaf.Row | None = None,
) -> list[laceleaf.Citation]:
    """A valid model box, then OCR lines (or OCR text without boxes), then the whole image."""
    extra = _extra_meta(spec, ev)
    if ev.problem is not None:
        return [unit.cite(location=laceleaf.WholeFile(), label=ev.label, meta={**extra, **_unresolved_meta(ev, "unit")})]
    if ev.bbox is not None:
        return [unit.cite(ev.quote, bbox=ev.bbox, label=ev.label, meta={**extra, "grounding": "model_bbox"})]
    miss: dict[str, Any] = {}
    if ev.quote and prepared_ocr is not None:
        ocr_hit = _select_ocr_match(prepared_ocr, ev.quote, ev.before_context, ev.after_context, miss=miss)
        if ocr_hit is not None:
            boxes, ocr_span, matched_text = ocr_hit
            ocr_meta: dict[str, Any] = {**extra, "grounding": "ocr_match"}
            if ocr_span is not None:
                ocr_meta["ocr_span"] = [ocr_span[0], ocr_span[1]]
            return [unit.cite(matched_text, bbox=box.rect, label=ev.label, meta=ocr_meta)
                    for box in boxes]
    if ev.quote:
        found = _cite_ocr_text(boxless_row, ev.quote, ev.before_context, ev.after_context,
                               miss=miss, label=ev.label, meta=extra)
        if found is not None:
            return found
    return [unit.cite(location=laceleaf.WholeFile(), label=ev.label,
                      meta={**extra, **miss, "grounding": "unit", "attempted_quote": ev.quote})]


def _ground_region_evidence(
    spec: EvidenceSpec,
    unit: laceleaf.Region,
    ev: Evidence,
    prepared_ocr: Any,
    get_region_text: Callable[[], tuple[str, list[int | None]]],
) -> list[laceleaf.Citation]:
    """A crop-relative model box mapped to the page, then a text match inside the region, then OCR lines fully
    inside it, then the region itself."""
    extra = _extra_meta(spec, ev)
    if ev.problem is not None:
        return [unit.cite(label=ev.label, meta={**extra, **_unresolved_meta(ev, "region")})]
    if ev.bbox is not None:
        return [unit.cite(ev.quote, bbox=ev.bbox, label=ev.label, meta={**extra, "grounding": "model_bbox"})]
    miss: dict[str, Any] = {}
    if ev.quote and unit.page is not None:
        reg_text, reg_offsets = get_region_text()
        span = _select_span(reg_text, ev.quote, ev.before_context, ev.after_context, value=_scalar(spec, ev), miss=miss) if reg_text else None
        if span is not None:
            pieces = unit._map_span_to_page(span[0], span[1], reg_offsets)
            if pieces:
                loc = laceleaf.TextSpan(pieces[0][0], pieces[-1][1], page=unit.page,
                                     spans=pieces if len(pieces) > 1 else None)
                return [unit.cite(location=loc, label=ev.label, meta={**extra, "grounding": "text_match"})]
    if ev.quote and prepared_ocr is not None:
        ocr_hit = _select_ocr_match(prepared_ocr, ev.quote, ev.before_context, ev.after_context, miss=miss)
        if ocr_hit is not None:
            boxes, ocr_span, matched_text = ocr_hit
            ocr_meta: dict[str, Any] = {**extra, "grounding": "ocr_match"}
            if ocr_span is not None:
                ocr_meta["ocr_span"] = [ocr_span[0], ocr_span[1]]
            return [unit.cite(matched_text, location=laceleaf.Box(*box.rect, page=unit.page), label=ev.label,
                              meta=ocr_meta)
                    for box in boxes]
    return [unit.cite(label=ev.label, meta={**extra, **miss, "grounding": "region", "attempted_quote": ev.quote})]


def _run_region(unit: laceleaf.Region, spec: EvidenceSpec, cfg: CallConfig) -> dict[str, Any] | list[dict[str, Any]]:
    mode = _surface_mode(cfg, "Region")
    if mode == "pdf":
        raise laceleaf.LaceleafError(
            "invalid_argument",
            "Region extraction does not support input_mode='pdf' because native PDF attachments expose "
            "off-region text; use input_mode='images' (default) or input_mode='text'",
        )
    ocr_row = _load_surface_ocr_row(unit, cfg.source) if cfg.source is not None else None
    eligible_lines = _filter_region_ocr_lines((ocr_row or {}).get("lines"), unit.box) if ocr_row is not None else []
    prepared_ocr = prepare_ocr_lines(eligible_lines, unit.page) if eligible_lines else None
    reg_text_cache: tuple[str, list[int | None]] | None = None

    def get_region_text() -> tuple[str, list[int | None]]:
        nonlocal reg_text_cache
        if reg_text_cache is None:
            reg_text_cache = unit._text_with_map()
        return reg_text_cache

    if mode == "text":
        if cfg.source is not None:
            user_content: str | list[dict[str, Any]] = (
                "\n".join(str(ln["text"]) for ln in eligible_lines) if eligible_lines else "(no extractable text)"
            )
        else:
            if unit.page is None:
                raise laceleaf.LaceleafError(
                    "invalid_argument",
                    "image regions have no embedded text; use input_mode='images' (default) or pass an OCR source=",
                )
            user_content = get_region_text()[0].strip() or "(no extractable text)"
    else:
        parts: list[dict[str, Any]] = [{"type": "image_url", "image_url": {"url": _encode_pil_png_uri(unit.image(dpi=cfg.dpi))}}]
        if cfg.source is not None and cfg.include_text and eligible_lines:
            parts.append({"type": "text", "text": "\n".join(str(ln["text"]) for ln in eligible_lines)})
        user_content = parts
    shape = Shape(page=False, bbox=mode != "text") if spec.grounded else Shape(page=False, bbox=False)
    groups = call_with_repair(spec, replace(cfg, input_mode=mode), user_content, shape)
    for group in groups:
        for ev in group:
            ev.cites = (
                _ground_region_evidence(spec, unit, ev, prepared_ocr, get_region_text)
                if spec.grounded
                else _ungrounded_cites(spec, ev, unit)
            )
    return _finish(spec, groups)


def _dispatch_selection(unit: laceleaf.Selection, spec: EvidenceSpec, cfg: CallConfig) -> dict[str, Any] | list[dict[str, Any]]:
    members = list(unit)
    if cfg.input_mode == "pdf" or any(isinstance(m, laceleaf.Page) for m in members):
        pages = [m for m in members if isinstance(m, laceleaf.Page)]
        if len(pages) != len(members):
            raise laceleaf.LaceleafError("invalid_argument", "page selection extraction requires Page units only")
        if not pages:
            raise laceleaf.LaceleafError("invalid_argument", "native PDF selection extraction requires at least one page")
        return _run_selected_pages(pages, spec, cfg)
    rows = [m for m in members if isinstance(m, laceleaf.Row)]
    if not rows:
        raise laceleaf.LaceleafError("invalid_argument", "group extraction requires a group of Row units")
    return _run_rows(rows, spec, cfg)


def _dispatch_file(unit: laceleaf.File, spec: EvidenceSpec, cfg: CallConfig) -> dict[str, Any] | list[dict[str, Any]]:
    if unit.kind == "text":
        return _run_text_file(unit, spec, cfg)
    if _is_image_file(unit):
        return _run_image_file(unit, spec, cfg)
    if unit.kind != "pdf" and not (unit.page_count is not None and unit.page_count > 0):
        raise laceleaf.LaceleafError(
            "invalid_argument",
            f"{spec.tool} does not support {unit.kind or 'binary'} files like {unit.file!r}; "
            "only PDFs, images, and plain-text files can be extracted directly",
        )
    return _run_pdf(unit, spec, cfg)


def run(unit: Unit, spec: EvidenceSpec, cfg: CallConfig) -> dict[str, Any] | list[dict[str, Any]]:
    """Run `spec` on one unit (or one selection) and return the tool's row, or its rows when `spec.multi`."""
    if isinstance(unit, laceleaf.Row):
        return _run_rows([unit], spec, cfg)
    if isinstance(unit, laceleaf.Selection):
        return _dispatch_selection(unit, spec, cfg)
    if isinstance(unit, laceleaf.Region):
        return _run_region(unit, spec, cfg)
    if isinstance(unit, laceleaf.File):
        return _dispatch_file(unit, spec, cfg)
    if isinstance(unit, laceleaf.Page):
        return _run_pdf(unit, spec, cfg)
    raise laceleaf.LaceleafError("invalid_argument", f"{spec.tool} does not support {type(unit).__name__} units")
