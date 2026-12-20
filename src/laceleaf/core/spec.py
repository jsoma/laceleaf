"""What a tool is: a name, declared columns, and a fingerprint of its code."""
import dataclasses
import datetime
import decimal
import dis
import enum
import functools
import inspect
import json
import math
import numbers
import pathlib
import re
import threading
import types
import weakref
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, Protocol, overload

import pyarrow as pa

if TYPE_CHECKING:
    import duckdb

from ..errors import LaceleafError
from ..schema import (
    LAYER_FIXED,
    LINES_COLUMN_TYPE,
    NAME,
    arrow_to_duck,
    col_arrow_type,
    duck_to_arrow,
    ensure_utf8,
    normalize_bindings,
)
from ..schema import digest as digest
from ..units import Citation, Document, Point

_TYPE_NAMES: dict[object, str] = {
    str: "str",
    int: "int",
    float: "float",
    bool: "bool",
    list[str]: "list[str]",
    list[float]: "list[float]",
    Point: "point",
    Citation: "cite",
    Document: "doc",
}


type ColumnsSpec = Mapping[str, Any] | Callable[[dict[str, Any]], Mapping[str, Any]]
type BindingsSpec = Mapping[str, Any] | Callable[[dict[str, Any]], Mapping[str, Any] | None]
type TagSpec = Callable[[dict[str, Any]], str | int | None]
type ToolTarget = Callable[..., Any] | ConfiguredTool


@dataclass(frozen=True, slots=True)
class InputHandle:
    """Worker-safe, fingerprintable reference to a validated bucket relation passed as a tool kwarg."""

    name: str
    kind: str

    def __str__(self) -> str:
        return self.name

    def __laceleaf_fingerprint__(self) -> tuple[str, str, str]:
        return ("RelationRef", "files" if self.kind == "collection" else self.kind, self.name)  # persisted fingerprint token


type ReferenceTarget = str | duckdb.DuckDBPyRelation
type ReferenceKeySpec = str | tuple[str, str] | None
type ReferenceSpec = (
    ReferenceTarget
    | Sequence[ReferenceTarget]
    | Mapping[str, ReferenceKeySpec]
    | Mapping[duckdb.DuckDBPyRelation, ReferenceKeySpec]
    | Mapping[ReferenceTarget, ReferenceKeySpec]
)


@dataclass(frozen=True, slots=True)
class ConfiguredTool:
    """A `@laceleaf.tool` function bundled with bound settings and default run options."""

    fn: Callable[..., Any]
    settings: Mapping[str, Any] | None = None
    columns: ColumnsSpec | None = None
    bindings: BindingsSpec | None = None
    using: str | Sequence[str] = ()
    reference: ReferenceSpec = ()
    batch: int | None = None
    input: Literal["unit", "selection"] | None = None   # overrides what the tool declares it takes
    parallel: int | None = None
    rate_limit: float | None = None
    recipe_ref_handles: tuple[str, ...] = field(default=(), repr=False, compare=False)

    @property
    def paid(self) -> bool:
        return is_paid(self)


def normalize_dep_names(raw: object) -> tuple[str, ...]:
    if isinstance(raw, str):
        return (raw,)
    if isinstance(raw, Sequence) and not isinstance(raw, (bytes, bytearray)) and all(isinstance(n, str) for n in raw):
        return tuple(raw)
    raise LaceleafError("invalid_argument", "using= and reference= take a name or a sequence of names")


def normalize_reference_spec(raw: object) -> tuple[tuple[str, ...], dict[str, tuple[str, str]]]:
    """Normalize `reference=` into `(ordered_names, {ref_name: (left_col, right_col)})`."""
    if isinstance(raw, str):
        return (raw,), {}
    if isinstance(raw, Mapping):
        names: list[str] = []
        keyed: dict[str, tuple[str, str]] = {}
        for ref_name, bind in raw.items():
            if not isinstance(ref_name, str) or not ref_name:
                raise LaceleafError("invalid_argument", "reference= mapping keys must be relation names")
            names.append(ref_name)
            if bind is None:
                continue
            if isinstance(bind, str) and bind:
                keyed[ref_name] = (bind, bind)
            elif (
                isinstance(bind, tuple)
                and len(bind) == 2
                and all(isinstance(c, str) and bool(c) for c in bind)
            ):
                keyed[ref_name] = (bind[0], bind[1])
            else:
                raise LaceleafError(
                    "invalid_argument",
                    f"reference[{ref_name!r}] key binding must be a column name, (unit_col, ref_col) tuple, or None",
                )
        return tuple(dict.fromkeys(names)), keyed
    if isinstance(raw, Sequence) and not isinstance(raw, (bytes, bytearray)) and all(isinstance(n, str) for n in raw):
        return tuple(dict.fromkeys(raw)), {}
    raise LaceleafError(
        "invalid_argument",
        "reference= takes a relation name, a sequence of names, or a mapping of {relation: key_column}",
    )


def merge_reference_spec(base: ReferenceSpec, extra: ReferenceSpec) -> ReferenceSpec:
    base_names, base_keys = normalize_reference_spec(base)
    extra_names, extra_keys = normalize_reference_spec(extra)
    merged_names = tuple(dict.fromkeys([*base_names, *extra_names]))
    merged_keys = {**base_keys, **extra_keys}
    if not merged_keys:
        return merged_names
    return {name: merged_keys.get(name) for name in merged_names}


def merge_dep_names(base: str | Sequence[str], extra: str | Sequence[str]) -> tuple[str, ...]:
    merged = [*normalize_dep_names(base), *normalize_dep_names(extra)]
    return tuple(dict.fromkeys(merged))


def unwrap_tool_fn(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Return the underlying user function wrapped by `@laceleaf.tool`, or `fn` itself."""
    declared: Any = getattr(fn, "__laceleaf__", None)
    if isinstance(declared, dict) and callable(declared.get("target")):
        target: Callable[..., Any] = declared["target"]
        return target
    return fn


def takes_selection(tool: "ToolTarget") -> bool:
    """Whether a run of `tool` hands it a Selection: a ConfiguredTool's `input=` beats the decorator's."""
    fn, override = (tool.fn, tool.input) if isinstance(tool, ConfiguredTool) else (tool, None)
    declared: dict[str, Any] = getattr(unwrap_tool_fn(fn), "__laceleaf__", {}) or {}
    return (override or declared.get("input")) == "selection"


def is_paid(tool: "ToolTarget") -> bool:
    """Whether `tool` spends money: `@laceleaf.tool(paid=True)`, or `paid=` a callable that says so for its settings."""
    fn = tool.fn if isinstance(tool, ConfiguredTool) else tool
    settings = (tool.settings or {}) if isinstance(tool, ConfiguredTool) else {}
    declared: dict[str, Any] = getattr(unwrap_tool_fn(fn), "__laceleaf__", {}) or {}
    return resolve_paid(declared.get("paid", False), settings)


def resolve_paid(raw: Any, settings: Mapping[str, Any]) -> bool:
    """Resolve a declared `paid=` (a bool, or a callable of the tool's settings) to a bool."""
    return bool(raw(dict(settings))) if callable(raw) else bool(raw)


def _first_positional_keyword_name(fn: Callable[..., Any]) -> str | None:
    try:
        first = next(iter(inspect.signature(fn).parameters.values()), None)
    except (TypeError, ValueError):
        return None
    if first is not None and first.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD:
        return first.name
    return None


class ToolFunction[**P, R](Protocol):
    """Typed callable returned by `@laceleaf.tool`: unit calls invoke the function; keyword-only calls configure."""

    fn: Callable[P, R]
    paid: bool

    @overload
    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> R: ...

    @overload
    def __call__(self, **kwargs: Any) -> ConfiguredTool: ...


class ToolDecorator(Protocol):
    """Decorator protocol returned by `@laceleaf.tool(...)`."""

    def __call__[**P, R](self, fn: Callable[P, R]) -> ToolFunction[P, R]: ...


@overload
def tool[**P, R](
    fn: Callable[P, R],
    *,
    columns: ColumnsSpec | None = None,
    bindings: BindingsSpec | None = None,
    name: str | None = None,
    input: Literal["unit", "selection"] = "unit",
    reference_args: str | Sequence[str] = (),
    version: str | int | None = None,
    tag: TagSpec | None = None,
    paid: bool = False,
) -> ToolFunction[P, R]: ...


@overload
def tool(
    fn: None = None,
    *,
    columns: ColumnsSpec | None = None,
    bindings: BindingsSpec | None = None,
    name: str | None = None,
    input: Literal["unit", "selection"] = "unit",
    reference_args: str | Sequence[str] = (),
    version: str | int | None = None,
    tag: TagSpec | None = None,
    paid: bool = False,
) -> ToolDecorator: ...


def tool(
    fn: Callable[..., Any] | None = None,
    *,
    columns: ColumnsSpec | None = None,
    bindings: BindingsSpec | None = None,
    name: str | None = None,
    input: Literal["unit", "selection"] = "unit",
    reference_args: str | Sequence[str] = (),
    version: str | int | None = None,
    tag: TagSpec | None = None,
    paid: bool = False,
) -> Any:
    """Turn your own function into a tool: laceleaf calls it once per file, page or row and saves what it returns.

    Write one for anything laceleaf does not read or compute itself (a file type, a parser, a lookup, a model call):

        @laceleaf.tool(columns={"sender": str, "subject": str, "amount": int})
        def read_email(f):                                # f is a laceleaf.File: f.text(), f.path (a str), f.file
            text = f.text()
            amount = re.search(r"[\\d,]+\\d", text).group(0)
            return {"sender": re.search(r"From: (.+)", text).group(1), "amount": int(amount.replace(",", "")),
                    "subject": re.search(r"Subject: (.+)", text).group(1),
                    "cite": f.cite(amount, label="amount")}   # where `amount` came from: the file, the exact span

        b.sync_folder("files", "mail", suffixes="eml")    # other kinds in the folder: a second collection, suffixes="pdf"
        b.run(read_email, over="files", into="emails")    # one call per file, saved as the table b["emails"]
        b.run(read_email, over="files", into="emails")    # again: no calls. Only new or changed files run
        b["emails"].search("harbor", column="subject").to_records()   # JSON-ready rows: file, sender, ..., cite

    What this gets you that calling the function in your own loop does not:
    - Run it again, or restart the app, and only new or changed files are processed (all of them after you edit the tool).
    - The result is a table in the bucket like a bundled tool's. `.search(q, column=...)` works on it (a column named
      `text` is searched without `column=`, also by `b.search([...], q)` across tables). Each citation carries its
      exact place: a span in the text or a page for `viewer.show(...)`. Review, snapshots
      and change tracking work on it too.
    - A file that raises does not stop the others; `b.errors()` lists it with its `file` name.
    What the function is handed depends on `over=`: `"files"` gives a `laceleaf.File`, `b.pages("files")` a `laceleaf.Page`,
    a table or another tool's output (`"page_text"`) a `laceleaf.Row`. See `help()` of each and `help(laceleaf.Bucket.run)`.
    `label=` on a citation names the column it supports, which is how the review queue shows it beside that field.

    `columns={"total": str}` types: `str`, `int`, `float`, `bool`, `list[str]`, `list[float]`, `laceleaf.Citation`,
    `laceleaf.Document`, or a PyArrow type such as `pa.date32()`. The tool returns a dict, a list of dicts, or `[]`.
    Rows carry the source's key columns (`file`, `page` over `page_text`); leave them out of `columns=`.
    `cite` is reserved: return `{"cite": row.cite(...)}` without declaring it (one citation or a list).

    `version=` pins the tool: it stands in for the tool's code, so code edits rerun nothing until it changes.
    `tag=` is a function of the settings whose value counts alongside the code, such as a bundled tool's engine.
    `paid=True` marks a tool whose calls spend money so `plan()` reports how many paid calls will run; `paid=` may
    also be a function of the settings, such as a tool that is paid only with a hosted engine.

    `input="unit"` (the default) calls the tool once per unit. `input="selection"` calls it with a `Selection`:
    once with every selected unit, or once per group with `run(..., group_by=)`.

    Calling the decorated tool with keyword arguments only (e.g. `my_tool(model="base")` or `my_tool()`)
    returns an inert `ConfiguredTool` with those settings bound. Direct unit tests can call `my_tool.fn(...)`
    or pass the unit argument directly.
    """
    if input not in ("unit", "selection"):
        raise LaceleafError("invalid_argument", f"input must be 'unit' or 'selection', not {input!r}")
    if version is not None and (
        isinstance(version, bool) or not isinstance(version, (str, int)) or not str(version).strip()
    ):
        raise LaceleafError("invalid_argument", "version must be a non-empty string, an integer, or None")
    if tag is not None and not callable(tag):
        raise LaceleafError("invalid_argument", "tag must be a callable of the tool's settings, or None")
    if type(paid) is not bool and not callable(paid):
        raise LaceleafError("invalid_argument", f"paid must be a bool or a callable of the tool's settings, not {paid!r}")
    if bindings is not None and not callable(bindings):
        if isinstance(bindings, Mapping):
            bindings = normalize_bindings(bindings)
        else:
            raise LaceleafError("invalid_argument", "bindings must be a mapping, a callable of the tool's settings, or None")
    ref_args = normalize_dep_names(reference_args)

    def mark(target: Callable[..., Any]) -> Any:
        raw_target = unwrap_tool_fn(target)
        meta = {
            "columns": columns,
            "bindings": bindings,
            "name": name,
            "input": input,
            "reference_args": ref_args,
            "version": version,
            "tag": tag,
            "paid": paid,
        }
        raw_target.__laceleaf__ = meta  # type: ignore[attr-defined]
        first_kw = _first_positional_keyword_name(raw_target)

        @functools.wraps(raw_target)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            if not args and (first_kw is None or first_kw not in kwargs):
                return ConfiguredTool(fn=raw_target, settings=dict(kwargs) if kwargs else None)
            return raw_target(*args, **kwargs)

        wrapper.fn = raw_target  # type: ignore[attr-defined]
        wrapper.paid = resolve_paid(paid, {})  # type: ignore[attr-defined]
        wrapper.__laceleaf__ = {**meta, "target": raw_target}  # type: ignore[attr-defined]
        return wrapper

    return mark(fn) if fn is not None else mark


_PLAIN: tuple[type[Any], ...] = (bool, int, float, complex, str, bytes)
_BY_REPR: tuple[type[Any], ...] = (datetime.date, datetime.time, datetime.timedelta, decimal.Decimal, pathlib.PurePath)


def _unwrap_descriptor(obj: Any) -> Any:
    if isinstance(obj, property):
        return obj.fget
    if isinstance(obj, (classmethod, staticmethod)):
        return obj.__func__
    if hasattr(obj, "func") and callable(getattr(obj, "func", None)):
        return obj.func
    return obj


def _fingerprint_scalar(value: Any, kind: type[Any]) -> list[Any] | None:
    if value is None or kind in _PLAIN or isinstance(value, _BY_REPR):
        return [kind.__name__, repr(value)]
    if isinstance(value, re.Pattern):
        return ["re.Pattern", repr(value.pattern), value.flags]
    return None


def _fingerprint_collection(value: Any, kind: type[Any], active: frozenset[int]) -> list[Any]:
    if id(value) in active:
        raise TypeError(f"self-referencing {kind.__name__}")
    nested = active | {id(value)}
    if kind is dict:
        return ["dict", sorted(([fingerprint(k, nested), fingerprint(v, nested)] for k, v in value.items()), key=repr)]
    items = [fingerprint(v, nested) for v in value]
    return [kind.__name__, sorted(items, key=repr) if kind in (set, frozenset) else items]


def fingerprint(value: Any, _active: frozenset[int] = frozenset()) -> list[Any]:
    """A settings value as nested lists that name every type, so 1, 1.0, True, [1] and (1,) all differ.

    Raises TypeError for a value with no stable written form.
    """
    kind = type(value)
    scalar = _fingerprint_scalar(value, kind)
    if scalar is not None:
        return scalar
    schema_fn = getattr(value, "model_json_schema", None)
    if isinstance(value, type) and callable(schema_fn):
        return [
            "pydantic_model",
            value.__name__,
            fingerprint(schema_fn(), _active),
        ]
    fp_fn = getattr(value, "__laceleaf_fingerprint__", None)
    if not isinstance(value, type) and callable(fp_fn):
        if id(value) in _active:
            raise TypeError(f"self-referencing {kind.__name__}")
        type_name = "laceleaf.tools.RelationRef" if kind is InputHandle else f"{kind.__module__}.{kind.__qualname__}"
        return [type_name, fingerprint(fp_fn(), _active | {id(value)})]
    if isinstance(value, tuple) and isinstance(getattr(kind, "_fields", None), tuple):   # a namedtuple
        return [f"{kind.__module__}.{kind.__qualname__}", fingerprint(dict(zip(kind._fields, value, strict=False)), _active)]
    if kind in (list, tuple, set, frozenset, dict):
        return _fingerprint_collection(value, kind, _active)
    raise TypeError(f"{kind.__name__} value {value!r}")


# A name holding any of these words is a secret. Only a name that is exactly `key` (extract's row key) is not.
_SECRET_WORDS: frozenset[str] = frozenset({
    "token", "tokens", "secret", "secrets", "password", "passwd", "passphrase", "pwd", "credential", "credentials",
    "auth", "authorization", "cookie", "bearer", "signature", "apikey", "key", "keys", "pem", "private",
})
_REDACTED = "<redacted>"
_READABLE_MAX_DEPTH = 8
_READABLE_MAX_ITEMS = 100


def is_secret_name(name: str) -> bool:
    """Whether any word of a setting or field name (split on `_` and camelCase) is a secret word."""
    if name == "key":
        return False
    return any(w.lower() in _SECRET_WORDS for w in re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d+", name))


def _type_label(value: Any) -> str:
    t = value if isinstance(value, type) else type(value)
    return f"{t.__module__}.{t.__qualname__}" if t.__module__ not in ("builtins", "__main__") else t.__qualname__


def readable_value(value: Any, depth: int = 0) -> Any:
    """A settings value as plain JSON data a person can read. Secret-named fields come out `<redacted>`; an
    object with no JSON form becomes `<TypeName>`. Never raises."""
    try:
        return _readable(value, depth)
    except Exception:
        return f"<{type(value).__qualname__}>"


def _readable_items(items: Any, depth: int) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for i, (k, v) in enumerate(items):
        if i >= _READABLE_MAX_ITEMS:
            out["..."] = "truncated"
            break
        key = str(k)
        out[key] = _REDACTED if v is not None and is_secret_name(key) else readable_value(v, depth + 1)
    return out


_UNHANDLED: object = object()


def _readable_leaf(value: Any, depth: int) -> Any:
    out: Any = _UNHANDLED
    if isinstance(value, InputHandle):
        out = value.name
    elif isinstance(value, enum.Enum):
        out = readable_value(value.value, depth + 1)
    elif isinstance(value, (datetime.date, datetime.time)):
        out = value.isoformat()
    elif isinstance(value, (decimal.Decimal, pathlib.PurePath)):
        out = str(value)
    elif isinstance(value, (bytes, bytearray, memoryview)):
        out = f"<{type(value).__qualname__} of {len(value)} bytes>"
    elif isinstance(value, type) or inspect.isroutine(value):
        out = _type_label(value) if isinstance(value, type) else getattr(value, "__qualname__", f"<{type(value).__qualname__}>")
    return out


def _readable_dataclass(value: Any, depth: int) -> dict[str, Any]:
    from .registry import EngineRef

    fields = [f.name for f in dataclasses.fields(value)]
    if isinstance(value, EngineRef):   # the registered engine: name and version, not its code fingerprint
        fields = [f for f in fields if f not in ("code_fp", "fn", "options")]
    return _readable_items(((f, getattr(value, f)) for f in fields), depth)


def _readable_container(value: Any, depth: int) -> Any:
    out: Any
    if dataclasses.is_dataclass(value):
        out = _readable_dataclass(value, depth)
    elif isinstance(value, Mapping):
        out = _readable_items(value.items(), depth)
    elif isinstance(value, tuple) and isinstance(getattr(type(value), "_fields", None), tuple):   # a namedtuple
        out = _readable_items(zip(type(value)._fields, value, strict=False), depth)
    elif isinstance(value, (list, tuple)):
        out = [readable_value(v, depth + 1) for v in value[:_READABLE_MAX_ITEMS]]
    elif isinstance(value, (set, frozenset)):
        out = sorted((readable_value(v, depth + 1) for v in list(value)[:_READABLE_MAX_ITEMS]), key=repr)
    else:
        dump = getattr(value, "model_dump", None)   # a pydantic model instance
        if callable(dump) and not isinstance(value, type):
            out = _readable_items(dump(mode="json").items(), depth)
        else:
            out = f"<{type(value).__qualname__}>"   # a repr can carry secrets, so an opaque object is only its type
    return out


def _readable(value: Any, depth: int) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else repr(value)
    if depth >= _READABLE_MAX_DEPTH:
        return f"<{type(value).__qualname__}>"
    leaf = _readable_leaf(value, depth)
    if leaf is not _UNHANDLED:
        return leaf
    return _readable_container(value, depth)


def _resolve_tool_columns(
    name: str,
    columns: ColumnsSpec | None,
    declared_cols: Any,
    settings: Mapping[str, Any],
) -> list[list[str]]:
    resolved_cols = columns if columns is not None else declared_cols
    if resolved_cols is None:
        raise LaceleafError(
            "columns_required",
            "declare the result columns with @laceleaf.tool(columns=...) or pass columns= to run; "
            "pass columns={} for a tool that returns only citations",
        )
    if callable(resolved_cols):
        try:
            resolved_cols = resolved_cols(dict(settings))
        except LaceleafError:
            raise
        except Exception as e:
            raise LaceleafError("invalid_argument", f"dynamic columns() failed for tool {name!r}: {e}") from e
    if not isinstance(resolved_cols, dict):
        raise LaceleafError("invalid_argument", "columns must be a dict of column name to type")
    parsed = [[col_name, _type_name(col_name, col_type)] for col_name, col_type in resolved_cols.items()]
    if len({col_name.lower() for col_name, _ in parsed}) < len(parsed):
        raise LaceleafError("invalid_argument", "two declared columns differ only by case")
    return parsed


def _resolve_tool_tag(name: str, raw_tag: Any, settings: Mapping[str, Any]) -> str | int | None:
    if raw_tag is None:
        return None
    try:
        resolved = raw_tag(dict(settings))
    except LaceleafError:
        raise
    except Exception as e:
        raise LaceleafError("invalid_argument", f"tag() failed for tool {name!r}: {e}") from e
    if resolved is not None and (isinstance(resolved, bool) or not isinstance(resolved, (str, int))):
        raise LaceleafError("invalid_argument", "tag() must return a string, an integer, or None")
    return resolved


def _resolve_tool_bindings(
    name: str,
    bindings: BindingsSpec | None,
    declared_bindings: Any,
    settings: Mapping[str, Any],
) -> dict[str, Any] | None:
    raw = bindings if bindings is not None else declared_bindings
    if raw is None:
        return None
    if callable(raw):
        try:
            resolved = raw(dict(settings))
        except LaceleafError:
            raise
        except Exception as e:
            raise LaceleafError("invalid_argument", f"dynamic bindings() failed for tool {name!r}: {e}") from e
        if resolved is None:
            return None
        return normalize_bindings(resolved)
    return normalize_bindings(raw)


class Tool:
    fn: Callable[..., Any]
    name: str
    columns: list[list[str]]
    bindings: dict[str, Any] | None
    settings: dict[str, Any]
    settings_sig: list[Any]
    code: str
    code_parts: dict[str, Any]
    version: str | int | None
    paid: bool
    mutable_globals: tuple[str, ...]
    unhashable_mutable: tuple[str, ...]
    _initial_globals: dict[str, str]

    def __init__(
        self,
        fn: Any,
        columns: ColumnsSpec | None = None,
        settings: Mapping[str, Any] | None = None,
        bindings: BindingsSpec | None = None,
    ) -> None:
        if not callable(fn):
            raise LaceleafError("invalid_argument", "a tool must be callable")
        raw_fn = unwrap_tool_fn(fn)
        declared: dict[str, Any] = getattr(raw_fn, "__laceleaf__", {}) or getattr(fn, "__laceleaf__", {})
        self.fn = raw_fn
        self.version = declared.get("version")
        self.paid = resolve_paid(declared.get("paid", False), settings or {})
        raw_name = declared.get("name") or getattr(raw_fn, "__name__", type(raw_fn).__name__)
        if not isinstance(raw_name, str) or not raw_name.isprintable():
            raise LaceleafError("invalid_argument", f"a tool's name is printable text, not {raw_name!r}")
        self.name = raw_name
        if settings is not None and not (isinstance(settings, dict) and all(isinstance(k, str) for k in settings)):
            raise LaceleafError("invalid_argument", "settings must be a dict of keyword arguments")
        self.settings = dict(settings or {})
        self.keyword_inputs: set[str] = set()
        self._check_settings()
        try:
            self.settings_sig = fingerprint(self.settings)
        except TypeError as e:
            raise LaceleafError("invalid_argument", f"a settings value cannot be compared from run to run: {e}") from None
        self.columns = _resolve_tool_columns(self.name, columns, declared.get("columns"), self.settings)
        self.bindings = _resolve_tool_bindings(self.name, bindings, declared.get("bindings"), self.settings)
        raw_tag = _resolve_tool_tag(self.name, declared.get("tag"), self.settings)
        self.code, self.code_parts, self._initial_globals = _file_fingerprint(
            self.fn, name=self.name, version=self.version, tag=raw_tag
        )
        self._reference_args = tuple(declared.get("reference_args") or ())
        self.mutable_globals = tuple(self.code_parts.get("mutable", ()))
        self.unhashable_mutable = tuple(
            name for name in self.mutable_globals if name not in self.code_parts.get("globals", {})
        )

    @functools.cached_property
    def settings_json(self) -> str:
        """The settings this tool runs with as readable JSON: `{"tool", "version", "settings"}`, where `settings`
        holds every keyword parameter in signature order, the bound value or else the default, with registered
        engines as their name and version and secret-named values `<redacted>`. Never raises."""
        merged: dict[str, Any] = {}
        try:
            params = list(inspect.signature(self.fn).parameters.values())[1:]
        except (TypeError, ValueError):
            params = []
        for p in params:
            if p.kind not in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY):
                continue
            if p.name in self.settings:
                merged[p.name] = self.settings[p.name]
            elif p.default is not p.empty and p.name not in self._reference_args:
                merged[p.name] = p.default
        merged.update((k, v) for k, v in self.settings.items() if k not in merged)
        doc: dict[str, Any] = {"tool": self.name}
        if self.version is not None:
            doc["version"] = self.version
        doc["settings"] = readable_value(merged)
        try:
            return json.dumps(doc, ensure_ascii=True, default=lambda v: f"<{type(v).__qualname__}>")
        except (TypeError, ValueError):
            return json.dumps({"tool": self.name, "settings": None})

    def changed_tracked_globals(self) -> list[str]:
        """Names of tracked module globals whose fingerprint changed since this `Tool` was constructed."""
        if self.version is not None:
            return []
        after = tracked_globals_snapshot(self.fn)
        return [
            name
            for name in sorted(self._initial_globals.keys() | after.keys())
            if self._initial_globals.get(name) != after.get(name)
        ]

    def _check_settings(self) -> None:
        try:
            params = list(inspect.signature(self.fn).parameters.values())
        except (TypeError, ValueError):
            return
        accepted = {p.name for p in params[1:] if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)}
        self.keyword_inputs = accepted - self.settings.keys()
        if any(p.kind is p.VAR_KEYWORD for p in params):
            return
        unknown = sorted(set(self.settings) - accepted)
        if unknown:
            raise LaceleafError(
                "unknown_setting",
                f"tool {self.name!r} does not accept setting(s) {', '.join(unknown)}; "
                f"accepted settings: {sorted(accepted)}",
            )


def _type_name(column: object, declared: object) -> str:
    if isinstance(column, str) and column.lower() == "cite":
        raise LaceleafError(
            "invalid_argument",
            "column name 'cite' is reserved for laceleaf's automatic default citation column; "
            "omit it from columns= to keep default 'cite', or declare named laceleaf.Citation column(s) instead",
        )
    if (
        not isinstance(column, str)
        or not NAME.match(column)
        or column.lower() in LAYER_FIXED
        or column.lower().startswith("_laceleaf")
    ):
        raise LaceleafError("invalid_argument", f"column name {column!r} is reserved or not a plain identifier")
    if isinstance(declared, pa.DataType):
        return arrow_to_duck(declared)
    if isinstance(declared, str):
        if declared in _TYPE_NAMES.values():
            return declared
        stripped = declared.strip()
        upper = stripped.upper()
        if upper.startswith(("STRUCT(", "LIST(")) or upper.endswith("[]"):
            return arrow_to_duck(duck_to_arrow(stripped))
    try:
        return _TYPE_NAMES[declared]
    except (KeyError, TypeError):
        raise LaceleafError(
            "invalid_argument",
            f"column {column!r} has unsupported type {declared!r}; use str, int, "
            f"float, bool, list[str], list[float], laceleaf.Point, laceleaf.Citation, laceleaf.Document, or a PyArrow DataType",
        ) from None


def _unwrap_callable(fn: Any) -> Any:
    if hasattr(fn, "__code__"):
        return fn
    return type(fn).__call__ if callable(fn) else None


def code_fingerprint(fn: Any) -> str:
    """A hash of the function's own compiled body: bytecode, constants and names used, nested functions included."""
    target = _unwrap_callable(fn)
    code = getattr(target, "__code__", None)
    if code is None:
        return digest("no-code", getattr(target, "__qualname__", repr(type(target))))
    return _analyze_code(code).body_digest


FILE_FORM: str = "2:"   # fingerprint format covering the tool body plus reached constants and helpers in its module


def _file_fingerprint(
    fn: Any, *, name: str, version: str | int | None = None, tag: str | int | None = None
) -> tuple[str, dict[str, Any], dict[str, str]]:
    """The tool's code identity and its per-part digests. Without a version it is the body's fingerprint plus
    reached module constants, helpers and classes; the tool's name and a version replace all of that, so code
    edits rerun nothing until the version changes. A tag (a bundled tool's engine identity) is added to either.
    The parts always describe the live code, so a plan can say what a pin is holding back."""
    code, parts = _code_fingerprint_parts(fn)
    initial_globals = dict(parts["globals"])
    if tag is not None:
        parts["globals"]["tag"] = digest("tag", tag)
    if version is None:
        return (code if tag is None else FILE_FORM + digest(code, ["tag", tag])), parts, initial_globals
    parts["globals"]["version"] = digest("version", version)
    return "version:" + digest("version", name, version, tag), parts, {}


def _code_fingerprint_parts(fn: Any) -> tuple[str, dict[str, Any]]:
    body = code_fingerprint(fn)
    target = _unwrap_callable(fn)
    target = getattr(target, "__func__", target)
    if not isinstance(target, types.FunctionType):
        return FILE_FORM + body, {"body": body, "globals": {}}
    parts: dict[str, set[str]] = {}
    mutable: set[str] = set()
    written = _collect_written_globals(target, target.__module__)
    reached = _reached(target, target.__module__, {id(target)}, parts, target, mutable, written)
    flat = {
        name: next(iter(vals)) if len(vals) == 1 else digest(*sorted(vals))
        for name, vals in sorted(parts.items())
    }
    code_parts: dict[str, Any] = {"body": body, "globals": flat}
    if mutable:
        code_parts["mutable"] = sorted(mutable)
    return FILE_FORM + digest(body, reached), code_parts


def tracked_globals_snapshot(fn: Any) -> dict[str, str]:
    """Per-name digests of the module globals currently tracked in `fn`'s fingerprint."""
    _, parts = _code_fingerprint_parts(fn)
    return dict(parts["globals"])


_SKIP_CLASS_ATTRS: frozenset[str] = frozenset({
    "__dict__",
    "__weakref__",
    "__doc__",
    "__module__",
    "__firstlineno__",
    "__static_attributes__",
})


def _class_fingerprint(
    cls: type[Any],
    module: str,
    seen: set[int],
    parts: dict[str, set[str]],
    root: types.FunctionType,
    mutable: set[str],
    written: frozenset[tuple[int, str]] = frozenset(),
) -> list[Any]:
    """Fingerprint a same-module class: its bases, class constants, and methods (recursing into reached helpers)."""
    bases: list[Any] = []
    for base in cls.__bases__:
        if base is object:
            continue
        if base.__module__ == module and id(base) not in seen:
            seen.add(id(base))
            bases.append([base.__qualname__, _class_fingerprint(base, module, seen, parts, root, mutable, written)])
        else:
            bases.append(f"{base.__module__}.{base.__qualname__}")
    members: list[Any] = []
    for attr_name in sorted(cls.__dict__):
        if attr_name in _SKIP_CLASS_ATTRS:
            continue
        raw_val = cls.__dict__[attr_name]
        unwrapped = _unwrap_descriptor(raw_val)
        if callable(unwrapped):
            unwrapped = unwrap_tool_fn(unwrapped)
        if isinstance(unwrapped, types.FunctionType):
            method_parts = _analyze_code(unwrapped.__code__).parts
            nested = _reached(unwrapped, module, seen, parts, root, mutable, written)
            members.append([attr_name, "method", method_parts, nested])
        else:
            const = _constant(raw_val)
            if const is not None:
                members.append([attr_name, "const", const])
    return [cls.__qualname__, bases, members]


def _reached(
    fn: types.FunctionType,
    module: str,
    seen: set[int],
    parts: dict[str, set[str]],
    root: types.FunctionType,
    mutable: set[str] | None = None,
    written: frozenset[tuple[int, str]] = frozenset(),
) -> list[Any]:
    """[name, what it is] for each global name the function's body uses that is a constant, function, or class of `module`."""
    found: list[Any] = []
    ns = id(fn.__globals__)
    for name in _analyze_code(fn.__code__).global_names:
        if (ns, name) in written:
            continue
        value = fn.__globals__.get(name, fn)
        if callable(value) and not isinstance(value, type):
            value = unwrap_tool_fn(value)
        constant = _constant(value)
        if mutable is not None and isinstance(value, (dict, list, set)):
            mutable.add(name)
        if constant is not None:
            found.append([name, constant])
            parts.setdefault(name, set()).add(digest("constant", constant))
        elif isinstance(value, types.FunctionType) and value.__module__ == module and value is not fn:
            helper = _analyze_code(value.__code__)
            if value is not root:
                parts.setdefault(name, set()).add(helper.helper_digest)
            if id(value) in seen:
                found.append([name, "counted"])
            else:
                seen.add(id(value))
                found.append([name, helper.parts, _reached(value, module, seen, parts, root, mutable, written)])
        elif isinstance(value, type) and value.__module__ == module:
            if id(value) in seen:
                found.append([name, "counted"])
            else:
                seen.add(id(value))
                cls_fp = _class_fingerprint(
                    value, module, seen, parts, root, mutable if mutable is not None else set(), written
                )
                parts.setdefault(name, set()).add(digest("class", cls_fp))
                found.append([name, "class", cls_fp])
    return found


def diff_code_parts(old: object, new: object) -> list[str] | None:
    """Names of the parts (tool body, watched constants, watched helpers) that differ between two per-name digests."""
    if not (isinstance(old, dict) and isinstance(new, dict)):
        return None
    old_body, new_body = old.get("body"), new.get("body")
    old_globals, new_globals = old.get("globals"), new.get("globals")
    if not (
        isinstance(old_body, str)
        and isinstance(new_body, str)
        and isinstance(old_globals, dict)
        and isinstance(new_globals, dict)
    ):
        return None
    changed: list[str] = []
    if old_body != new_body:
        changed.append("tool body")
    for name in sorted(old_globals.keys() | new_globals.keys()):
        if old_globals.get(name) != new_globals.get(name):
            changed.append(str(name))
    return changed or None


@dataclass(frozen=True, slots=True)
class _CodeAnalysis:
    """Immutable static bytecode analysis derived solely from a `types.CodeType`."""

    parts: tuple[Any, ...]
    body_digest: str
    helper_digest: str
    global_names: tuple[str, ...]
    written_global_names: frozenset[str]
    cacheable: bool = True


_IMMUTABLE_CONST_TYPES: frozenset[type[Any]] = frozenset({
    type(None),
    bool,
    int,
    float,
    complex,
    str,
    bytes,
    type(Ellipsis),
})
_CODE_ANALYSIS_LOCK = threading.Lock()
_CODE_ANALYSIS_CACHE: weakref.WeakKeyDictionary[types.CodeType, _CodeAnalysis] = weakref.WeakKeyDictionary()


def _is_cacheable_const(value: Any) -> bool:
    kind = type(value)
    if kind in _IMMUTABLE_CONST_TYPES:
        return True
    if kind in (tuple, frozenset):
        return all(_is_cacheable_const(v) for v in value)
    return False


def _compute_code_analysis(code: types.CodeType) -> _CodeAnalysis:
    global_names: set[str] = set()
    written_names: set[str] = set()
    for instr in dis.get_instructions(code):
        op = instr.opname
        if op in ("LOAD_GLOBAL", "LOAD_NAME"):
            global_names.add(str(instr.argval))
        elif op in ("STORE_GLOBAL", "DELETE_GLOBAL"):
            written_names.add(str(instr.argval))
    consts: list[Any] = []
    cacheable = True
    for const in code.co_consts:
        if isinstance(const, types.CodeType):
            nested = _analyze_code(const)
            global_names.update(nested.global_names)
            written_names.update(nested.written_global_names)
            consts.append(nested.parts)
            cacheable = cacheable and nested.cacheable
        else:
            if cacheable and not _is_cacheable_const(const):
                cacheable = False
            consts.append(_const(const))
    parts = (code.co_code.hex(), tuple(consts), tuple(code.co_names), code.co_argcount, code.co_kwonlyargcount)
    return _CodeAnalysis(
        parts=parts,
        body_digest=digest(parts),
        helper_digest=digest("helper", parts),
        global_names=tuple(sorted(global_names)),
        written_global_names=frozenset(written_names),
        cacheable=cacheable,
    )


def _analyze_code(code: types.CodeType) -> _CodeAnalysis:
    try:
        with _CODE_ANALYSIS_LOCK:
            cached = _CODE_ANALYSIS_CACHE.get(code)
    except TypeError:
        cached = None
    if cached is not None:
        return cached
    analysis = _compute_code_analysis(code)
    if analysis.cacheable:
        with _CODE_ANALYSIS_LOCK:
            existing = _CODE_ANALYSIS_CACHE.get(code)
            if existing is not None:
                return existing
            _CODE_ANALYSIS_CACHE[code] = analysis
    return analysis


def _global_names(code: types.CodeType) -> set[str]:
    return set(_analyze_code(code).global_names)


def _written_global_names(code: types.CodeType) -> set[str]:
    return set(_analyze_code(code).written_global_names)


def _visit_written_globals_cls(
    cls: type[Any],
    module: str,
    seen: set[int],
    written: set[tuple[int, str]],
) -> None:
    for base in cls.__bases__:
        if base is not object and base.__module__ == module and id(base) not in seen:
            seen.add(id(base))
            _visit_written_globals_cls(base, module, seen, written)
    for attr_name, raw_val in cls.__dict__.items():
        if attr_name in _SKIP_CLASS_ATTRS:
            continue
        unwrapped = _unwrap_descriptor(raw_val)
        if callable(unwrapped):
            unwrapped = unwrap_tool_fn(unwrapped)
        if isinstance(unwrapped, types.FunctionType) and id(unwrapped) not in seen:
            seen.add(id(unwrapped))
            _visit_written_globals_fn(unwrapped, module, seen, written)


def _visit_written_globals_value(
    value: Any,
    caller: types.FunctionType,
    module: str,
    seen: set[int],
    written: set[tuple[int, str]],
) -> None:
    if callable(value) and not isinstance(value, type):
        value = unwrap_tool_fn(value)
    if getattr(value, "__module__", None) != module or value is caller or id(value) in seen:
        return
    if isinstance(value, types.FunctionType):
        seen.add(id(value))
        _visit_written_globals_fn(value, module, seen, written)
    elif isinstance(value, type):
        seen.add(id(value))
        _visit_written_globals_cls(value, module, seen, written)


def _visit_written_globals_fn(
    target: types.FunctionType,
    module: str,
    seen: set[int],
    written: set[tuple[int, str]],
) -> None:
    ns = id(target.__globals__)
    analysis = _analyze_code(target.__code__)
    for name in analysis.written_global_names:
        written.add((ns, name))
    for name in analysis.global_names:
        value = target.__globals__.get(name, target)
        _visit_written_globals_value(value, target, module, seen, written)


def _collect_written_globals(fn: types.FunctionType, module: str) -> frozenset[tuple[int, str]]:
    """Collect (id(globals_dict), name) pairs written via STORE_GLOBAL/DELETE_GLOBAL across `fn` and reached callables."""
    written: set[tuple[int, str]] = set()
    seen: set[int] = {id(fn)}
    _visit_written_globals_fn(fn, module, seen, written)
    return frozenset(written)


def _constant(value: Any, _active: frozenset[int] = frozenset()) -> list[Any] | None:
    """A written form of a module constant, or None for anything that is not one."""
    kind = type(value)
    if value is None or kind in (bool, int, float, str, bytes):
        return [kind.__name__, repr(value)]
    if isinstance(value, re.Pattern):
        return ["re.Pattern", repr(value.pattern), value.flags]
    if kind in (tuple, list, set, frozenset, dict):
        if id(value) in _active:
            return ["cycle"]
        nested = _active | {id(value)}
        if kind is dict:
            items: list[Any] = [
                None if None in pair else pair
                for pair in ([_constant(k, nested), _constant(v, nested)] for k, v in value.items())
            ]
        else:
            items = [_constant(v, nested) for v in value]
    else:
        return None
    if any(item is None for item in items):
        return None
    return [kind.__name__, items if kind in (tuple, list) else sorted(items, key=repr)]


def _code_parts(code: types.CodeType) -> tuple[Any, ...]:
    return _analyze_code(code).parts


def _const(value: Any) -> Any:
    if isinstance(value, types.CodeType):
        return _analyze_code(value).parts
    if isinstance(value, tuple):
        return tuple(_const(v) for v in value)
    if isinstance(value, frozenset):
        return tuple(sorted(repr(v) for v in value))
    return repr(value)


# ---- coercing result values to the declared types -----------------------------------

def coerce_str(value: object) -> str:
    if isinstance(value, str):
        return ensure_utf8(value)
    raise TypeError


def _int(value: object) -> int:
    if type(value) is not int:
        if isinstance(value, bool) or not isinstance(value, numbers.Integral):
            raise TypeError
        value = int(value)
    if -0x8000000000000000 <= value <= 0x7FFFFFFFFFFFFFFF:
        return value
    raise OverflowError


def _float(value: object) -> float:
    if type(value) is float:
        return value
    if isinstance(value, numbers.Real) and not isinstance(value, bool):
        return float(value)
    raise TypeError


def _bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    raise TypeError


def _list_of(item: Callable[[object], Any]) -> Callable[[object], list[Any]]:
    def coerce(value: object) -> list[Any]:
        if isinstance(value, (list, tuple)):
            return [None if x is None else item(x) for x in value]
        raise TypeError
    coerce._returns_fresh_copy = True  # type: ignore[attr-defined]
    return coerce


_FLOAT64_EXACT_INT_MAX: int = 1 << 53
_FLOAT64_EXACT_INT_MIN: int = -(1 << 53)


def _coerce_point(value: object) -> dict[str, float]:
    if isinstance(value, Point):
        return {"lat": value.lat, "lon": value.lon}
    if isinstance(value, Mapping) and len(value) == 2 and "lat" in value and "lon" in value:
        try:
            p = Point(value["lat"], value["lon"])
        except LaceleafError as exc:
            raise ValueError(exc.message) from None
        return {"lat": p.lat, "lon": p.lon}
    raise TypeError("expected laceleaf.Point or {'lat': ..., 'lon': ...}")


_coerce_point._returns_fresh_copy = True  # type: ignore[attr-defined]


# Each raises TypeError, ValueError or OverflowError for a value its column cannot hold.
COERCE: dict[str, Callable[[object], Any]] = {
    "str": coerce_str,
    "int": _int,
    "float": _float,
    "bool": _bool,
    "list[str]": _list_of(coerce_str),
    "list[float]": _list_of(_float),
    "point": _coerce_point,
}
for _col_kind, _col_fn in COERCE.items():
    _col_fn._laceleaf_expected_type = _col_kind  # type: ignore[attr-defined]


def _check_nested_utf8(value: object) -> None:
    if isinstance(value, str):
        ensure_utf8(value)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _check_nested_utf8(item)
    elif isinstance(value, dict):
        for k, v in value.items():
            _check_nested_utf8(k)
            _check_nested_utf8(v)


def _coerce_line_coord(v: object) -> float | None:
    if type(v) is float:
        return v
    if type(v) is int and _FLOAT64_EXACT_INT_MIN <= v <= _FLOAT64_EXACT_INT_MAX:
        return float(v)
    return None


def _coerce_lines_fast(value: object) -> list[dict[str, Any]] | None:
    """Fast path for `LINES_COLUMN_TYPE` lists/tuples of 5-key dicts; returns `None` to fall back to Arrow."""
    if type(value) is not list and type(value) is not tuple:
        return None
    out: list[dict[str, Any]] = []
    append = out.append
    for item in value:
        if type(item) is not dict or len(item) != 5:
            return None
        try:
            text, x0, y0, x1, y1 = item["text"], item["x0"], item["y0"], item["x1"], item["y1"]
        except KeyError:
            return None
        if type(text) is not str:
            return None
        ensure_utf8(text)
        fx0 = x0 if type(x0) is float else _coerce_line_coord(x0)
        fy0 = y0 if type(y0) is float else _coerce_line_coord(y0)
        fx1 = x1 if type(x1) is float else _coerce_line_coord(x1)
        fy1 = y1 if type(y1) is float else _coerce_line_coord(y1)
        if fx0 is None or fy0 is None or fx1 is None or fy1 is None:
            return None
        append({"text": text, "x0": fx0, "y0": fy0, "x1": fx1, "y1": fy1})
    return out


def coerce_for(col_type: str) -> Callable[[object], Any]:
    """Return a value coercer for a built-in column type or a PyArrow-backed nested type."""
    builtin = COERCE.get(col_type)
    if builtin is not None:
        return builtin
    arrow_type = col_arrow_type(col_type)

    def _coerce_arrow(value: object) -> Any:
        _check_nested_utf8(value)
        try:
            arr = pa.array([value], type=arrow_type)
        except (pa.ArrowException, TypeError, ValueError, OverflowError) as exc:
            raise TypeError(str(exc)) from None
        return arr[0].as_py()

    _coerce_arrow._returns_fresh_copy = True  # type: ignore[attr-defined]
    _coerce_arrow._laceleaf_expected_type = col_type  # type: ignore[attr-defined]

    if arrow_type == LINES_COLUMN_TYPE:
        def _coerce_lines_column(value: object) -> Any:
            fast = _coerce_lines_fast(value)
            return _coerce_arrow(value) if fast is None else fast

        _coerce_lines_column._returns_fresh_copy = True  # type: ignore[attr-defined]
        _coerce_lines_column._laceleaf_expected_type = col_type  # type: ignore[attr-defined]
        return _coerce_lines_column

    return _coerce_arrow

