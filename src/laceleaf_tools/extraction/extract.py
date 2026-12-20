"""Bundled schema-driven LLM extraction (`extract`) with grounded citations over PDFs, transcripts, and rows.

The default `"litellm"` backend calls `litellm.completion` with a LiteLLM `provider/name` model such as
`"openai/gpt-4.1-mini"`, `"gemini/gemini-2.5-flash"` or `"ollama/llama3"`. LiteLLM reads each provider's
standard key variable (`OPENAI_API_KEY`, `GEMINI_API_KEY`, `ANTHROPIC_API_KEY`, ...); `api_base=` and
`api_key=` pass straight through. Register custom or offline backends via `register_extractor`.
"""
from __future__ import annotations

import inspect
import json
import math
import types
from collections.abc import Callable, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from enum import Enum
from functools import lru_cache
from typing import Annotated, Any, Literal, Union, get_args, get_origin

from pydantic import BaseModel, Field, TypeAdapter, ValidationError, ValidationInfo, create_model, field_validator

import laceleaf
from laceleaf import ConfiguredTool
from laceleaf import offline as offline_mod
from laceleaf.errors import import_optional
from laceleaf.log import get_logger, heartbeat
from laceleaf.units import Unit

from .._common._llm import request
from .._common._registry import EngineRef, EngineRegistry, copy_tool_metadata
from . import _evidence
from ._evidence import _AUTO_INPUT_MODE, CallConfig, Decoded, Evidence, EvidenceSpec, Issues, Shape
from ._evidence import Template as Template

_log = get_logger("laceleaf.extract")
_HEARTBEAT_EVERY_S: float = 5.0
_EXTRACT_TOOL_VERSION: str = "2"
_VALID_INPUT_MODES: frozenset[str] = frozenset({"text", "pdf", "images"})
_SCALAR_TYPES: frozenset[type[Any]] = frozenset({str, int, float, bool})

type SourceSpec = str | Sequence[str] | Template | laceleaf.Relation | laceleaf.InputHandle | None


@dataclass(frozen=True, slots=True)
class ExtractorRef(EngineRef):
    """Fingerprintable extractor backend identity bound into tool settings (`api_key` is not fingerprinted)."""

    api_base: str | None = None
    api_key: str | None = field(default=None, repr=False, compare=False)

    def __laceleaf_fingerprint__(self) -> tuple[str | None, ...]:
        return (*self.identity, self.api_base)

    def __laceleaf_portable_kwargs__(self) -> dict[str, Any] | None:
        return None


_REGISTRY: EngineRegistry[ExtractorRef] = EngineRegistry(
    label="extractor",
    allowed_options=frozenset(
        {"model", "api_base", "api_key", "schema", "input_mode", "response_format", "messages", "multi", "max_tokens"}
    ),
    ref_type=ExtractorRef,
)


def _response_field(obj: Any, name: str) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name)
    return getattr(obj, name, None)


def _extract_litellm_content(response: Any, model: str) -> Any:
    choices = _response_field(response, "choices")
    if not isinstance(choices, Sequence) or isinstance(choices, (str, bytes, bytearray)) or not choices:
        raise laceleaf.LaceleafError("invalid_result", f"extractor {model!r} returned no completion choices")
    choice = choices[0]
    finish_reason = _response_field(choice, "finish_reason")
    message = _response_field(choice, "message")
    refusal = _response_field(message, "refusal")
    if isinstance(refusal, str) and refusal.strip():
        raise laceleaf.LaceleafError("invalid_result", f"extractor {model!r} refused request: {refusal.strip()}")
    if isinstance(finish_reason, str):
        norm_reason = finish_reason.strip().lower()
        if norm_reason in ("length", "max_tokens"):
            raise laceleaf.LaceleafError(
                "invalid_result",
                f"extractor {model!r} output truncated (finish_reason={finish_reason!r})",
            )
        if norm_reason == "content_filter":
            raise laceleaf.LaceleafError(
                "invalid_result",
                f"extractor {model!r} blocked by content filter (finish_reason={finish_reason!r})",
            )
    return _response_field(message, "content")


def _litellm_extract(
    system_prompt: str,
    user_content: str | list[dict[str, Any]],
    *,
    model: str | None = None,
    response_format: dict[str, Any] | None = None,
    api_base: str | None = None,
    api_key: str | None = None,
    messages: Sequence[Mapping[str, Any]] | None = None,
    max_tokens: int | None = None,
) -> Any:
    if not model or not model.strip():
        raise laceleaf.LaceleafError("invalid_argument", "model= is required for the 'litellm' extractor, e.g. 'openai/gpt-4.1-mini'")
    offline_mod.check_litellm_offline(model, api_base, op="extract(engine='litellm')")
    litellm = import_optional(
        "litellm",
        "The 'litellm' extractor needs litellm. Install it with python -m pip install 'laceleaf[llm]'.",
    )

    msg_list: list[dict[str, Any]] = (
        [dict(m) for m in messages]
        if messages is not None
        else [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]
    )
    completion_kwargs: dict[str, Any] = {
        "model": model,
        "messages": msg_list,
        "response_format": response_format,
        "temperature": 0,
        "drop_params": True,
        "api_base": api_base,
        "api_key": api_key,
    }
    if max_tokens is not None:
        completion_kwargs["max_tokens"] = max_tokens
    response = request(litellm, **completion_kwargs)
    return _extract_litellm_content(response, model)


def register_extractor(name: str, fn: Callable[..., Any], *, version: str | int = "1") -> None:
    """Register a named extractor callable `(system_prompt, user_content, ...) -> dict | str`."""
    _REGISTRY.register(name, fn, version=version)


def unregister_extractor(name: str) -> None:
    """Remove a previously registered extractor by name."""
    _REGISTRY.unregister(name)


register_extractor("litellm", _litellm_extract, version="1")


def _unwrap_annotation(ann: Any) -> tuple[Any, bool]:
    """Unwrap `Annotated` and `T | None` into `(inner_type, is_nullable)`."""
    nullable = False
    while True:
        origin = get_origin(ann)
        if origin is Annotated:
            ann = get_args(ann)[0]
            continue
        if origin in (Union, types.UnionType):
            args = [a for a in get_args(ann) if a is not type(None)]
            nullable = nullable or (len(args) < len(get_args(ann)))
            if len(args) == 1:
                ann = args[0]
                continue
        return ann, nullable


def _annotation_to_laceleaf_type(field_name: str, ann: Any) -> Any:
    inner, _nullable = _unwrap_annotation(ann)
    if inner in _SCALAR_TYPES:
        return inner
    if isinstance(inner, type) and issubclass(inner, Enum):
        return str
    origin = get_origin(inner)
    if origin is Literal:
        vals = get_args(inner)
        val_types = {type(v) for v in vals}
        if len(val_types) == 1:
            t = next(iter(val_types))
            if t in _SCALAR_TYPES:
                return t
    if origin in (list, Sequence):
        item_args = get_args(inner)
        if len(item_args) == 1:
            if item_args[0] is str:
                return list[str]
            if item_args[0] in (float, int):
                return list[float]
    raise laceleaf.LaceleafError(
        "invalid_argument",
        f"schema field {field_name!r} has unsupported column type {ann!r}; "
        "use str, int, float, bool, list[str], list[float], Literal, Enum, or Optional variants",
    )


_TYPE_NAMES: dict[str, Any] = {
    "str": str, "text": str, "string": str, "varchar": str,
    "int": int, "integer": int, "bigint": int,
    "float": float, "number": float, "double": float, "real": float, "decimal": float,
    "bool": bool, "boolean": bool,
    "list[str]": list[str], "varchar[]": list[str], "list[float]": list[float], "double[]": list[float],
}
_SCHEMA_TYPES = (str, int, float, bool, list[str], list[float])


_SPEC_KEYS = frozenset({"type", "description", "choices", "ge", "le"})


def _choices_field(name: str, choices: Any, declared: Any) -> Any:
    """`choices` as `Literal[...] | None`: the field holds one of the listed values or None. The values are text or
    numbers; a declared `int` needs whole numbers, and numbers are stored as `float` unless all are whole or `int`
    is declared."""
    if (
        not isinstance(choices, (list, tuple)) or not choices
        or not all(isinstance(c, (str, int, float)) and not isinstance(c, bool) for c in choices)
    ):
        raise laceleaf.LaceleafError("invalid_argument", f"schema field {name!r}: choices must be a non-empty list of text or numbers")
    text = [isinstance(c, str) for c in choices]
    if any(text) and not all(text):
        raise laceleaf.LaceleafError("invalid_argument", f"schema field {name!r}: choices must be all text or all numbers")
    want = _TYPE_NAMES.get(declared.strip().lower()) if isinstance(declared, str) else declared
    if declared is not None and want not in (str, int, float):
        raise laceleaf.LaceleafError("invalid_argument", f"schema field {name!r}: choices need type str, int or float, not {declared!r}")
    if declared is not None and (want is str) != all(text):
        raise laceleaf.LaceleafError(
            "invalid_argument", f"schema field {name!r}: type {declared!r} does not match its choices {list(choices)!r}",
        )
    if not all(text):
        if not all(math.isfinite(c) for c in choices):
            raise laceleaf.LaceleafError("invalid_argument", f"schema field {name!r}: choices must be finite numbers")
        whole = all(float(c).is_integer() for c in choices)
        if want is int and not whole:
            raise laceleaf.LaceleafError(
                "invalid_argument", f"schema field {name!r}: type {declared!r} needs whole-number choices, not {list(choices)!r}",
            )
        as_int = want is int or (want is None and whole and all(isinstance(c, int) for c in choices))
        choices = [int(c) if as_int else float(c) for c in choices]
    return Literal[tuple(dict.fromkeys(choices))] | None  # type: ignore[valid-type]


def _field_bounds(name: str, spec: Mapping[Any, Any]) -> dict[str, int | float]:
    bounds = {key: spec[key] for key in ("ge", "le") if key in spec}
    if bounds:
        if "choices" in spec:
            raise laceleaf.LaceleafError("invalid_argument", f"schema field {name!r}: bounds cannot accompany choices")
        if any(type(n) not in (int, float) or (isinstance(n, float) and not math.isfinite(n))
               for n in bounds.values()):
            raise laceleaf.LaceleafError("invalid_argument", f"schema field {name!r}: bounds must be finite numbers")
        if "ge" in bounds and "le" in bounds and bounds["ge"] > bounds["le"]:
            raise laceleaf.LaceleafError("invalid_argument", f"schema field {name!r}: ge must not exceed le")
    return bounds


def _dict_schema_field(name: Any, spec: Any) -> tuple[Any, Any]:
    if not isinstance(name, str) or not name.isidentifier() or name.startswith("_"):
        raise laceleaf.LaceleafError(
            "invalid_argument", f"schema field names are identifiers that do not start with _, not {name!r}",
        )
    description = None
    bounds = {}
    if isinstance(spec, Mapping):
        if unknown := sorted(str(k) for k in spec if k not in _SPEC_KEYS):
            raise laceleaf.LaceleafError(
                "invalid_argument",
                f"schema field {name!r}: unknown key(s) {', '.join(unknown)}; a field spec takes type, description, choices, ge, le",
            )
        description = spec.get("description")
        if description is not None and not isinstance(description, str):
            raise laceleaf.LaceleafError("invalid_argument", f"schema field {name!r}: description must be text")
        bounds = _field_bounds(name, spec)
        if "choices" in spec:
            return _choices_field(name, spec["choices"], spec.get("type")), Field(default=None, description=description)
        spec = spec.get("type", str)
    if isinstance(spec, str):
        if spec.strip().lower() not in _TYPE_NAMES:
            raise laceleaf.LaceleafError(
                "invalid_argument",
                f"schema field {name!r}: unknown type {spec!r}; use one of {', '.join(sorted(_TYPE_NAMES))}",
            )
        spec = _TYPE_NAMES[spec.strip().lower()]
    if spec not in _SCHEMA_TYPES:
        raise laceleaf.LaceleafError(
            "invalid_argument",
            f"schema field {name!r}: type must be one of str, int, float, bool, list[str], list[float] "
            f"(or its name), not {spec!r}",
        )
    if bounds and spec not in (int, float):
        raise laceleaf.LaceleafError("invalid_argument", f"schema field {name!r}: bounds require int or float")
    if spec is int and any(n != int(n) for n in bounds.values()):
        raise laceleaf.LaceleafError("invalid_argument", f"schema field {name!r}: int bounds must be whole numbers")
    if spec is int:
        bounds = {key: int(n) for key, n in bounds.items()}
    return spec | None, Field(default=None, description=description, **bounds)


def _schema_from_dict(schema: Mapping[Any, Any]) -> type[BaseModel]:
    """`{"amount": float, "vendor": "str", "date": {"type": "str", "description": "signing date"}}` as a model whose
    fields are all optional (a document may not state every one)."""
    fields = {name: _dict_schema_field(name, spec) for name, spec in schema.items()}
    return create_model("Extracted", **fields)  # type: ignore[call-overload,no-any-return]


def _check_schema(schema: Any) -> type[BaseModel]:
    if isinstance(schema, Mapping):
        schema = _schema_from_dict(schema)
    if not (isinstance(schema, type) and issubclass(schema, BaseModel)):
        raise laceleaf.LaceleafError(
            "invalid_argument", f"schema must be a Pydantic BaseModel subclass or a {{field: type}} dict, not {schema!r}",
        )
    if not schema.model_fields:
        raise laceleaf.LaceleafError("invalid_argument", "schema must define at least one field")
    return schema


def extract_columns(schema: type[BaseModel]) -> dict[str, Any]:
    """Derive Laceleaf layer column types directly from a Pydantic `BaseModel` subclass."""
    model_cls = _check_schema(schema)
    return {
        name: _annotation_to_laceleaf_type(name, info.annotation)
        for name, info in model_cls.model_fields.items()
    }


def _explicitly_declares_param(fn: Callable[..., Any], name: str) -> bool:
    try:
        param = inspect.signature(fn).parameters.get(name)
    except (TypeError, ValueError):
        return False
    return param is not None and param.kind in (
        inspect.Parameter.KEYWORD_ONLY,
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
    )


_FIELD_LINE = '"field": <field name from the schema>'
_VALUE_LINE = '"value": <the value as a string: text as plain text; numbers, booleans and lists as JSON, e.g. 0, false, ["a"]>'


def _build_system_prompt(spec: EvidenceSpec, schema: type[BaseModel], instruction: str, shape: Shape) -> str:
    entry = _evidence.entry_prompt(spec, shape, [_FIELD_LINE], [_VALUE_LINE])
    schema_text = json.dumps(schema.model_json_schema(by_alias=False), sort_keys=True)
    instr = f"\n{instruction.strip()}" if instruction.strip() else ""
    if not spec.grounded:
        if spec.multi:
            return (
                "Generate or fill every matching structured item for the provided record using the provided source and "
                "your general knowledge, returning strict JSON only.\n"
                f"Target item value schema:\n{schema_text}\n"
                'Return a JSON object {"items": [{"found": [...]}, ...]} with one element per item. Each item\'s found '
                f"array has one entry per populated field in that item, each entry {entry}. "
                'Return {"items": []} when no matching items apply. '
                "Leave a field out of an item's found array only when it genuinely does not apply or cannot be determined."
                + instr
            )
        return (
            "Generate or fill the requested structured fields for each record using the provided source and your general "
            "knowledge, returning strict JSON only.\n"
            f"Target value schema:\n{schema_text}\n"
            f'Return a JSON object {{"found": [...]}} with one entry per field, each entry {entry}. '
            "Leave a field out of found only when it genuinely does not apply or cannot be determined."
            + instr
        )
    extra = (
        " For each quote, copy the entire source value plus 1-3 adjacent words verbatim in reading order on the same line "
        "when available, including neighboring table cells. Do not shorten multi-word values. "
        "Never join a column header from another line. "
        'For example, from "Oak Street 17 North" return value "17" and quote "Street 17 North". '
        "When a value repeats in the source, use the surrounding words from the relevant row "
        "so the quote occurs only once. Keep the value itself unchanged."
    ) + instr
    if spec.multi:
        return (
            "Extract every matching structured item from the source and return strict JSON only.\n"
            f"Target item value schema:\n{schema_text}\n"
            'Return a JSON object {"items": [{"found": [...]}, ...]} with one element per item. Each item\'s found '
            f"array has one entry per field explicitly present in that item, each entry {entry}. "
            'Return {"items": []} when no matching items appear (do not emit empty placeholder items for blank or cover pages). '
            "Leave a field out of an item's found array when it is not explicitly present in that item."
            + extra
        )
    return (
        "Extract structured fields from the source and return strict JSON only.\n"
        f"Target value schema:\n{schema_text}\n"
        f'Return a JSON object {{"found": [...]}} with one entry per field explicitly present in the source, each entry {entry}. '
        "Leave a field out of found when it is not explicitly present."
        + extra
    )


def _wire_value(name: str, info: Any, raw: Any) -> Any:
    """A wire value as pydantic should see it: text fields keep the string, other fields decode it as JSON."""
    if not isinstance(raw, str):
        return raw
    _inner, nullable = _unwrap_annotation(info.annotation)
    if _annotation_to_laceleaf_type(name, info.annotation) is str:
        text = raw.strip()
        return None if (text == "" and nullable) else text
    text = raw.strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def _error_lines(err: ValidationError) -> list[tuple[str, str]]:
    return [(".".join(str(p) for p in e.get("loc", ())), e.get("msg", "validation error")) for e in err.errors()]


def _decode_fields(
    schema: type[BaseModel], entries: Sequence[Mapping[str, Any]], path: str, issues: Issues,
) -> list[Decoded]:
    """Keep one entry per schema field with a value. A field with no entry is None. A duplicate or unknown field
    is a repair (then the first entry wins). A value that fails the schema is also a repair: if the retry still
    has it, that field is None and its citation carries the message in `meta["value_error"]`."""
    fields = schema.model_fields
    present: dict[str, tuple[int, Any]] = {}
    seen: dict[str, int] = {}
    for idx, entry in enumerate(entries):
        name = entry.get("field")
        if not isinstance(name, str) or name not in fields:
            issues.repair(f"{path}[{idx}].field", f"must be one of {list(fields)}; got {name!r}")
            continue
        if name in seen:
            issues.repair(f"{path}[{idx}].field", f"{name!r} already has an entry at {path}[{seen[name]}]; give one entry per field",
                          name)
            continue
        seen[name] = idx
        value = _wire_value(name, fields[name], entry.get("value"))
        if value is not None:
            present[name] = (idx, value)
    dumped, errors = _validate_values(schema, present, path, issues)
    out: list[Decoded] = []
    for name, (idx, _) in present.items():
        if name in errors:
            out.append(Decoded(idx, name, None, error="; ".join(errors[name])))
        elif dumped.get(name) is not None:
            out.append(Decoded(idx, name, dumped[name]))
    return out


_accepted_fields: ContextVar[dict[str, Any]] = ContextVar("_accepted_fields")


@lru_cache(maxsize=64)
def _recording_model(schema: type[BaseModel], _validator_generation: object, partial: bool) -> type[BaseModel]:
    """Keep successful field values even if Pydantic rejects a sibling or the model as a whole."""
    @field_validator("*", mode="after")
    @classmethod
    def record(cls: type[BaseModel], value: Any, info: ValidationInfo) -> Any:
        _accepted_fields.get()[info.field_name] = value
        return value

    recording = create_model(schema.__name__, __base__=schema, __validators__={"_laceleaf_record_field": record})
    if partial:
        # Whole-model hooks can require every input. Keep the inherited field
        # validators, including their order and access to previously validated fields.
        decorators = recording.__pydantic_decorators__
        recording.__pydantic_decorators__ = replace(decorators, model_validators={}, root_validators={})
        recording.model_rebuild(force=True)
    return recording


def _validate_values(
    schema: type[BaseModel], present: Mapping[str, tuple[int, Any]], path: str, issues: Issues,
) -> tuple[dict[str, Any], dict[str, list[str]]]:
    """Validate against the declared model. Missing entries are allowed; invalid supplied fields need repair."""
    values = {name: value for name, (_, value) in present.items()}
    accepted: dict[str, Any] = {}
    # Rebuilding a model replaces its compiled validator; rebuild our derived model then too.
    decorators = schema.__pydantic_decorators__
    partial = bool(decorators.model_validators or decorators.root_validators) and any(
        name not in values and field.is_required() for name, field in schema.model_fields.items()
    )
    recording = _recording_model(schema, schema.__pydantic_validator__, partial)
    token = _accepted_fields.set(accepted)
    try:
        model = recording.model_validate(values, by_name=True, by_alias=False)
    except ValidationError as exc:
        errors: dict[str, list[str]] = {}
        for error in exc.errors():
            loc = error["loc"]
            if error["type"] == "missing" and loc and loc[0] not in values:
                continue
            names = [loc[0]] if loc and loc[0] in values else list(values)
            for name in names:
                idx = present[name][0]
                msg = error["msg"]
                issues.repair(f"{path}[{idx}].value ({name})", msg, name)
                errors.setdefault(name, []).append(msg)
        # A partial model can lack fields required by default factories and model serializers.
        dumped = {
            name: TypeAdapter(schema.model_fields[name].rebuild_annotation()).dump_python(accepted[name], mode="json")
            for name in present if name in accepted and name not in errors
        }
        return dumped, errors
    finally:
        _accepted_fields.reset(token)
    return model.model_dump(mode="json", include=set(values), by_alias=False), {}


def _apply_item_key(out: dict[str, Any], key_fields: tuple[str, ...] | None) -> None:
    if key_fields is None:
        return
    if len(key_fields) == 1:
        val = out.get(key_fields[0])
        if val is not None:
            out["key"] = str(val)
        return
    vals = [out.get(k) for k in key_fields]
    if any(v is not None for v in vals):
        out["key"] = json.dumps(vals, separators=(",", ":"))


def _folder(schema: type[BaseModel], key_fields: tuple[str, ...] | None) -> Callable[[list[list[Evidence]]], list[dict[str, Any]]]:
    order = {name: i for i, name in enumerate(schema.model_fields)}

    def fold(groups: list[list[Evidence]]) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for group in groups:
            out: dict[str, Any] = dict.fromkeys(schema.model_fields)
            cites: list[laceleaf.Citation] = []
            for ev in sorted(group, key=lambda e: order[str(e.label)]):
                out[str(ev.label)] = ev.data
                cites.extend(ev.cites)
            out["cite"] = cites
            _apply_item_key(out, key_fields)
            rows.append(out)
        return rows
    return fold


def _extract_spec(
    schema: type[BaseModel],
    instruction: str,
    *,
    multi: bool = False,
    key: tuple[str, ...] | None = None,
    reasoning: bool = False,
    confidence: bool = False,
    grounded: bool = True,
) -> EvidenceSpec:
    """Use one wire entry per found field for every engine."""
    def prompt(shape: Shape) -> str:
        return _build_system_prompt(spec, schema, instruction, shape)

    spec = EvidenceSpec(
        name=schema.__name__,
        tool="extract",
        system_prompt=prompt,
        entry_lead={"field": {"type": "string", "enum": list(schema.model_fields)}},
        entry_body={"value": {"type": "string"}},
        decode=lambda entries, path, issues: _decode_fields(schema, entries, path, issues),
        fold=_folder(schema, key),
        multi=multi,
        reasoning=reasoning,
        confidence=confidence,
        grounded=grounded,
    )
    return spec


def _response_format(
    schema: type[BaseModel],
    *,
    include_page: bool,
    include_bbox: bool,
    multi: bool = False,
    reasoning: bool = False,
    confidence: bool = False,
    grounded: bool = True,
) -> dict[str, Any]:
    """JSON-schema `response_format` extract sends for `schema`."""
    spec = _extract_spec(schema, "", multi=multi, reasoning=reasoning, confidence=confidence, grounded=grounded)
    return _evidence.response_format(spec, Shape(page=include_page, bbox=include_bbox))


def _validate_multi_and_max_tokens(multi: Any, max_tokens: Any) -> tuple[bool, int | None]:
    if not isinstance(multi, bool):
        raise laceleaf.LaceleafError("invalid_argument", f"multi must be a bool, not {multi!r}")
    if max_tokens is not None and (isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens <= 0):
        raise laceleaf.LaceleafError("invalid_argument", f"max_tokens must be a positive integer or None, not {max_tokens!r}")
    return multi, max_tokens


def _validate_flags(**flags: Any) -> None:
    for name, value in flags.items():
        if not isinstance(value, bool):
            raise laceleaf.LaceleafError("invalid_argument", f"{name} must be a bool, not {value!r}")
    if flags.get("grounded") is False and (flags.get("reasoning") or flags.get("confidence")):
        raise laceleaf.LaceleafError(
            "invalid_argument",
            "reasoning=True and confidence=True require grounded=True (they are stored on field citations); "
            "add explicit schema fields instead when grounded=False",
        )


def _normalize_key(
    key: str | Sequence[str] | None,
    *,
    multi: bool,
    schema: type[BaseModel],
) -> tuple[str, ...] | None:
    if key is None:
        return None
    if not multi:
        raise laceleaf.LaceleafError("invalid_argument", "key= is only supported when multi=True")
    if isinstance(key, str):
        if not key.strip():
            raise laceleaf.LaceleafError("invalid_argument", "key field name must be non-empty")
        fields: tuple[str, ...] = (key,)
    elif isinstance(key, Sequence) and not isinstance(key, (bytes, bytearray)):
        if not key:
            raise laceleaf.LaceleafError("invalid_argument", "key must be a non-empty field name or sequence of field names")
        raw_fields: list[str] = []
        for item in key:
            if not isinstance(item, str) or not item.strip():
                raise laceleaf.LaceleafError("invalid_argument", f"key fields must be non-empty strings, got {item!r}")
            raw_fields.append(item)
        if len(set(raw_fields)) != len(raw_fields):
            raise laceleaf.LaceleafError("invalid_argument", f"key fields must be unique, got {raw_fields!r}")
        fields = tuple(raw_fields)
    else:
        raise laceleaf.LaceleafError(
            "invalid_argument",
            f"key must be None, a field name, or a sequence of field names, not {key!r}",
        )
    unknown = [f for f in fields if f not in schema.model_fields]
    if unknown:
        raise laceleaf.LaceleafError(
            "invalid_argument",
            f"key field(s) {unknown!r} not in schema {schema.__name__!r} (available: {sorted(schema.model_fields)})",
        )
    return fields


def _unit_label(unit: Unit, schema: type[BaseModel]) -> str:
    label: str | None = None
    if isinstance(unit, laceleaf.Page):
        label = f"{unit.file} p.{unit.number}"
    elif isinstance(unit, laceleaf.Region):
        label = f"{unit.file} p.{unit.page}" if unit.page is not None else unit.file
    elif isinstance(unit, laceleaf.File):
        label = unit.file
    elif isinstance(unit, laceleaf.Selection):
        if unit.group_key is not None:
            label = (
                ", ".join(str(v) for v in unit.group_key)
                if isinstance(unit.group_key, tuple)
                else str(unit.group_key)
            )
        else:
            label = f"{schema.__name__} ({len(unit)} items)" if len(unit) else schema.__name__
    elif isinstance(unit, laceleaf.Row):
        file_val = unit.get("file")
        if isinstance(file_val, str) and file_val.strip():
            page_val = unit.get("page")
            label = f"{file_val} p.{page_val}" if page_val is not None else file_val
        elif unit.ref:
            label = unit.ref
    if label:
        return label
    fallback = getattr(unit, "file", None) or getattr(unit, "ref", None)
    return str(fallback) if fallback else schema.__name__


@laceleaf.tool(
    name="extract",
    columns=lambda settings: extract_columns(settings["schema"]),
    reference_args=("source",),
    tag=_REGISTRY.version_tag_fn(_EXTRACT_TOOL_VERSION, default="litellm"),
    paid=True,
)
def _extract_tool(  # noqa: PLR0913
    unit: Unit,
    *,
    schema: type[BaseModel],
    multi: bool = False,
    key: str | Sequence[str] | None = None,
    source: Any = None,
    engine: str | ExtractorRef = "litellm",
    model: str | None = None,
    instruction: str = "",
    input_mode: str = "text",
    dpi: int = 150,
    retries: int = 1,
    max_tokens: int | None = None,
    include_text: bool = True,
    reasoning: bool = False,
    confidence: bool = False,
    grounded: bool = True,
) -> dict[str, Any] | list[dict[str, Any]]:
    if type(retries) is not int or retries < 0:
        raise laceleaf.LaceleafError("invalid_argument", f"retries must be a non-negative integer, not {retries!r}")
    if type(include_text) is not bool:
        raise laceleaf.LaceleafError("invalid_argument", f"include_text must be a bool, not {include_text!r}")
    norm_multi, norm_max_tokens = _validate_multi_and_max_tokens(multi, max_tokens)
    _validate_flags(reasoning=reasoning, confidence=confidence, grounded=grounded)
    model_cls = _check_schema(schema)
    extract_columns(model_cls)
    norm_key = _normalize_key(key, multi=norm_multi, schema=model_cls)
    engine_ref = engine if isinstance(engine, ExtractorRef) else None
    entry = _REGISTRY.get(engine)
    engine_options: dict[str, Any] = {"schema": model_cls}
    if norm_multi or _explicitly_declares_param(entry.fn, "multi"):
        engine_options["multi"] = norm_multi
    unit_label = _unit_label(unit, model_cls)
    model_label = model if model else entry.name
    raw_fn = entry.fn

    def _call_with_heartbeat(*args: Any, **kwargs: Any) -> Any:
        with heartbeat(
            _log,
            lambda elapsed: f"extract: {unit_label} waiting on {model_label} ({elapsed:.0f} s; keep it running)",
            interval_s=_HEARTBEAT_EVERY_S,
        ):
            return raw_fn(*args, **kwargs)

    cfg = CallConfig(
        entry=replace(entry, fn=_call_with_heartbeat),
        model=model,
        api_base=engine_ref.api_base if engine_ref is not None else None,
        api_key=engine_ref.api_key if engine_ref is not None else None,
        source=source,
        input_mode=input_mode,
        dpi=dpi,
        retries=retries,
        max_tokens=norm_max_tokens,
        engine_options=engine_options,
        include_text=include_text,
    )
    spec = _extract_spec(model_cls, instruction, multi=norm_multi, key=norm_key,
                         reasoning=reasoning, confidence=confidence, grounded=grounded)
    return _evidence.run(unit, spec, cfg)


def _normalize_source(source: SourceSpec, input_mode: str) -> Any:
    if source is None or isinstance(source, (laceleaf.Relation, laceleaf.InputHandle)):
        return source
    if input_mode != "text":
        raise laceleaf.LaceleafError("invalid_argument", f"input_mode={input_mode!r} only accepts source=None or a Relation")
    if isinstance(source, Template):
        return source
    if isinstance(source, str):
        if not source.strip():
            raise laceleaf.LaceleafError("invalid_argument", "source column name must be non-empty")
        return source
    if isinstance(source, Sequence) and not isinstance(source, (bytes, bytearray)):
        cols = [str(c) for c in source]
        if not cols or any(not c.strip() for c in cols) or len(set(cols)) != len(cols):
            raise laceleaf.LaceleafError("invalid_argument", f"source column list must be non-empty and unique, got {cols!r}")
        return tuple(cols)
    raise laceleaf.LaceleafError(
        "invalid_argument",
        f"source must be None, a Relation, column name, column list, or Template, not {source!r}",
    )


def extract(  # noqa: PLR0913
    *,
    schema: type[BaseModel] | Mapping[str, Any],
    multi: bool = False,
    key: str | Sequence[str] | None = None,
    source: SourceSpec = None,
    engine: str | ExtractorRef = "litellm",
    model: str | None = None,
    api_base: str | None = None,
    api_key: str | None = None,
    instruction: str = "",
    input_mode: str | None = None,
    dpi: int = 150,
    retries: int = 1,
    max_tokens: int | None = None,
    include_text: bool = True,
    input: Literal["unit", "selection"] = "unit",
    reasoning: bool = False,
    confidence: bool = False,
    grounded: bool = True,
) -> ConfiguredTool:
    """Configure Pydantic-schema LLM extraction over PDFs, regions, images, transcripts, groups, or table rows.

        class Contract(BaseModel):
            project: str | None = None
            amount: float | None = None

        b.run(laceleaf_tools.extract(schema=Contract, model="anthropic/claude-haiku-5-5"), over="page_text", into="facts")
        row = b["facts"].rows()[0]
        # {'file': 'minutes.pdf', 'page': 1, 'project': 'water main repair', 'amount': 1250000.0,
        #  'unit_ref': 'facts:1.0', 'input_unit_ref': 'page_text_embedded:1.0', 'cite': [Citation(...), ...]}

        # One record per file, when a record runs across pages: one call sees every page of the file.
        b.run(laceleaf_tools.extract(schema=Contract, model="anthropic/claude-haiku-5-5", input="selection"),
              over=b["page_text"], group_by="file", into="records")
        # {'file': 'minutes.pdf', 'project': 'water main repair', 'amount': 1250000.0, 'key': None,
        #  'unit_ref': 'records:1.0', 'input_unit_ref': '_group:...', 'cite': [Citation(...), ...]}  # cites on pages 1, 2

        # Save human corrections in a keyed bucket table: b.add_table("fixes", [...], key=["file", "field"], mode="append").

    Numeric fields accept inclusive bounds, e.g. `{"score": {"type": "float", "ge": 0, "le": 1}}`.
    `schema` may also be a dict of field name to type, every field optional: `{"project": str, "amount": "float",
    "signed": {"type": "str", "description": "signing date"}, "kind": {"choices": ["paving", "signs"]}}`. Type names (str, int, float, bool, list[str],
    list[float], or the column types VARCHAR, BIGINT, DOUBLE, BOOLEAN) let a schema arrive as JSON.

    A field comes back None unless the text states its value. For a value the reader has to work out (a category,
    which department a request concerns), say so in `instruction="..."`; a field description alone does not do it.
    Pass `grounded=False` for knowledge or row-enrichment tasks where values are not verbatim in the input; this omits
    `quote`, `page`, and `bbox` from the model schema, skips citation grounding, and emits no `not_located` citations.

    Set `multi=True` to extract 0..N matching items per unit (for example ledger or docket rows on each
    page); pass `key="field"` or `key=("field1", "field2")` to stabilize per-item row identity across
    reruns, and `max_tokens=` to raise completion output limits on dense pages (prefer `b.pages(...)`
    over whole files when extracting many items).

    `input="selection"` extracts once from all the rows of a selection, or of each group with `group_by=` (the
    per-file example above).
    On `laceleaf.Region` and standalone image `File` units, leaving `input_mode=None` defaults to `"images"`
    (sending only the cropped or upright image pixels); pass `include_text=False` to suppress upstream OCR
    lines from the model prompt while keeping them available for grounding.

    `reasoning=True` and `confidence=True` ask the model for a short reason and a 0-1 confidence per field; each
    lands in that field's citation as `meta["reasoning"]` / `meta["confidence"]` (an invalid confidence is None).

    - The default `'litellm'` backend needs a LiteLLM `model=` such as `"openai/gpt-4.1-mini"`; optional
      `api_base=` / `api_key=` pass straight to LiteLLM, which otherwise reads the provider's standard env var.
    - Register custom or offline backends with `register_extractor(...)`.
    - For audio/video files, transcribe first with `transcribe_audio` and run `extract(source="text")` over the
      transcript rows so citations chain back to source `TimeRange` locations.
    """
    eff_input_mode: str = _AUTO_INPUT_MODE if input_mode is None else input_mode
    if eff_input_mode not in _VALID_INPUT_MODES:
        raise laceleaf.LaceleafError("invalid_argument", f"unsupported input_mode {input_mode!r}; expected {sorted(_VALID_INPUT_MODES)}")
    if type(dpi) is not int or dpi <= 0:
        raise laceleaf.LaceleafError("invalid_argument", f"dpi must be a positive integer, not {dpi!r}")
    if type(retries) is not int or retries < 0:
        raise laceleaf.LaceleafError("invalid_argument", f"retries must be a non-negative integer, not {retries!r}")
    if type(include_text) is not bool:
        raise laceleaf.LaceleafError("invalid_argument", f"include_text must be a bool, not {include_text!r}")
    norm_multi, norm_max_tokens = _validate_multi_and_max_tokens(multi, max_tokens)
    _validate_flags(reasoning=reasoning, confidence=confidence, grounded=grounded)
    model_cls = _check_schema(schema)
    extract_columns(model_cls)
    norm_key = _normalize_key(key, multi=norm_multi, schema=model_cls)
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
    settings: dict[str, Any] = {
        "schema": model_cls,
        "multi": norm_multi,
        "key": norm_key,
        "source": _normalize_source(source, eff_input_mode),
        "engine": engine_ref,
        "model": model,
        "instruction": instruction,
        "input_mode": eff_input_mode,
        "dpi": dpi,
        "retries": retries,
        "max_tokens": norm_max_tokens,
        "include_text": include_text,
        "reasoning": reasoning,
        "confidence": confidence,
    }
    if not grounded:
        settings["grounded"] = False
    return ConfiguredTool(
        fn=_extract_tool.fn,
        input=input,
        settings=settings,
    )


copy_tool_metadata(extract, _extract_tool, copy_signature=False)
