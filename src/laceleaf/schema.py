"""Names, column types and the fixed Parquet schemas of the store."""
import functools
import hashlib
import json
import math
import numbers
import re
import threading
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import duckdb
import pyarrow as pa

from . import duck
from .errors import LaceleafError


def _parse_point_coord(value: object, label: str, lo: float, hi: float) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise LaceleafError("invalid_argument", f"Point {label} must be a finite real number, not {value!r}")
    try:
        num = float(value)
    except OverflowError:
        raise LaceleafError("invalid_argument", f"Point {label} must be a finite real number, not {value!r}") from None
    if not math.isfinite(num):
        raise LaceleafError("invalid_argument", f"Point {label} must be finite, not {value!r}")
    if not (lo <= num <= hi):
        raise LaceleafError("invalid_argument", f"Point {label} must be between {lo:g} and {hi:g}, got {num!r}")
    return 0.0 if num == 0.0 else num


@dataclass(frozen=True, slots=True)
class Point:
    """A WGS-84 geographic coordinate pair (`lat` in [-90, 90], `lon` in [-180, 180])."""

    lat: float
    lon: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "lat", _parse_point_coord(self.lat, "lat", -90.0, 90.0))
        object.__setattr__(self, "lon", _parse_point_coord(self.lon, "lon", -180.0, 180.0))

    def to_dict(self) -> dict[str, float]:
        """Plain JSON-serializable coordinate dict `{"lat": ..., "lon": ...}`."""
        return {"lat": self.lat, "lon": self.lon}

    def __laceleaf_fingerprint__(self) -> tuple[str, float, float]:
        return ("Point", self.lat, self.lon)


def digest(*parts: Any, size: int = 8) -> str:
    """Deterministic blake2b hex digest over JSON-serialized parts."""
    data = json.dumps(parts, sort_keys=True, default=repr).encode("utf-8")
    return hashlib.blake2b(data, digest_size=size).hexdigest()


def ensure_utf8(value: str) -> str:
    """Validate that `value` is encodable as UTF-8, raising `UnicodeEncodeError` if not."""
    if not value.isascii():
        value.encode("utf-8")
    return value

NAME: re.Pattern[str] = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
RESERVED_RELATIONS: frozenset[str] = frozenset({"citations"})
# Columns laceleaf adds to every layer; a tool may not declare them.
LAYER_FIXED: tuple[str, ...] = ("unit_ref", "input_unit_ref", "cite", "made_by", "key")
ATTEMPT: str = "_laceleaf_attempt"
ROW_HASH: str = "_laceleaf_hash"

POINT_ARROW_TYPE: pa.DataType = pa.struct([("lat", pa.float64()), ("lon", pa.float64())])
POINT_DUCK_TYPE: str = "STRUCT(lat DOUBLE, lon DOUBLE)"

# type name -> (DuckDB type, Arrow type)
TYPES: dict[str, tuple[str, pa.DataType]] = {
    "str": ("VARCHAR", pa.string()),
    "int": ("BIGINT", pa.int64()),
    "float": ("DOUBLE", pa.float64()),
    "bool": ("BOOLEAN", pa.bool_()),
    "list[str]": ("VARCHAR[]", pa.list_(pa.string())),
    "list[float]": ("DOUBLE[]", pa.list_(pa.float64())),
    "point": (POINT_DUCK_TYPE, POINT_ARROW_TYPE),
    "cite": ("VARCHAR", pa.string()),
    "doc": ("VARCHAR", pa.string()),    # a laceleaf.Document column holds the made document's unit_ref
}

# A layer's `lines` column: text lines with boxes normalized to the page. `citations.row_lines` reads it so
# `row.cite(...)` can highlight the lines a quote spans; `laceleaf_tools.ocr_pages` writes it.
LINE_STRUCT_TYPE: pa.DataType = pa.struct([
    ("text", pa.string()),
    ("x0", pa.float64()),
    ("y0", pa.float64()),
    ("x1", pa.float64()),
    ("y1", pa.float64()),
])
LINES_COLUMN_TYPE: pa.DataType = pa.list_(LINE_STRUCT_TYPE)

class UnitState(StrEnum):
    """A unit's state in `<layer>_status`. `REMOVED` is stored for a unit that left the selection; readers never see it."""
    DONE = "done"
    NOTHING_FOUND = "nothing_found"
    FAILED = "failed"
    WAITING = "waiting"
    OUT_OF_DATE = "out_of_date"
    REMOVED = "removed"


PUBLIC_STATES: tuple[UnitState, ...] = (
    UnitState.DONE, UnitState.NOTHING_FOUND, UnitState.FAILED, UnitState.WAITING, UnitState.OUT_OF_DATE,
)
SETTLED: tuple[UnitState, ...] = (UnitState.DONE, UnitState.NOTHING_FOUND)   # an attempt whose results are live

# One row per attempt on a unit. The newest row for a unit_ref (highest seq) is its
# whole status: `live` is the attempt whose results are current, NULL if none succeeded.
# `made_by`, `fn`, the three signatures and `settings` always describe the `live` attempt, so a failed
# or held attempt never changes what the current results are recorded as having been made with.
STATUS: pa.Schema = pa.schema([
    ("unit_ref", pa.string()),
    ("state", pa.string()),         # a UnitState: what a reader of the layer can see, or removed
    ("made_by", pa.string()),
    ("message", pa.string()),
    ("code", pa.string()),          # why the newest failed attempt failed
    ("last_attempt", pa.string()),  # outcome of the newest attempt; differs from state when it failed or waited over results
    ("live", pa.int64()),
    ("seq", pa.int64()),
    ("fn", pa.string()),            # fingerprint of the function that made `live`
    ("recipe_sig", pa.string()),    # settings + using names + reference names
    ("run_sig", pa.string()),       # recipe_sig + held reference snapshots
    ("using_sig", pa.string()),     # the upstream results this unit saw
    ("results_sig", pa.string()),   # this unit's own results, for layers that use this one
    ("ran_at", pa.timestamp("us", tz="UTC")),   # when the newest attempt executed (UTC); NULL if waiting / never run
    ("tokens_in", pa.int64()),      # prompt tokens the newest attempt's LLM calls used, as the tool reported them
    ("tokens_out", pa.int64()),     # completion tokens; NULL wherever nothing was reported
    ("cost", pa.float64()),         # provider-reported USD cost for the newest attempt; NULL when omitted
    ("model", pa.string()),         # the models those calls named, comma-separated
    ("settings", pa.string()),      # JSON: the tool name, version and settings that made `live`, secrets redacted
])

FILES: pa.Schema = pa.schema([
    ("unit_ref", pa.string()),
    ("file", pa.string()),
    ("page_count", pa.int64()),
    ("duration", pa.float64()),
    ("sha256", pa.string()),
    ("bytes", pa.int64()),
    ("blob", pa.string()),
    ("added_at", pa.timestamp("us", tz="UTC")),
    ("error", pa.string()),
    ("kind", pa.string()),
    ("mime", pa.string()),
    ("width", pa.int64()),
    ("height", pa.int64()),
    ("has_audio", pa.bool_()),
    ("has_video", pa.bool_()),
    ("scope", pa.string()),
    ("code", pa.string()),
])

# The documents of one layer column: a file collection whose rows belong to results. The view over it
# shows FILES' columns and where each document came from; the last column says which attempt made it.
DOCS: pa.Schema = pa.schema([
    ("unit_ref", pa.string()),
    ("file", pa.string()),
    ("page_count", pa.int64()),
    ("duration", pa.float64()),
    ("made_from", pa.string()),     # the unit_ref of the result that made it
    ("sha256", pa.string()),
    ("bytes", pa.int64()),
    ("blob", pa.string()),
    ("parent", pa.string()),        # a page range: the file it was cut from, and its first page there
    ("first_page", pa.int64()),
    ("cite", pa.string()),          # new_document(cite=...): the citation the tool passed
    (ATTEMPT, pa.int64()),
])


def check_name(name: object, what: str = "name") -> str:
    if (
        not isinstance(name, str)
        or not NAME.match(name)
        or name.lower() in RESERVED_RELATIONS
        or name.lower().startswith("_laceleaf")
    ):
        raise LaceleafError(
            "invalid_argument",
            f"{what} {name!r} must be a plain identifier (letters, digits, underscore) and not a reserved name",
        )
    return name


def has_cite(columns: Sequence[Sequence[str]]) -> bool:
    """A tool's results have the `cite` column unless it declared its own Citation columns."""
    return not any(col_type == "cite" for _, col_type in columns)


def cite_columns(entry: Mapping[str, Any]) -> list[str]:
    """The columns of a layer or table that hold explicitly declared citation references."""
    if entry.get("kind") == "table":
        return list(entry.get("cite_columns") or ())
    return [col_name for col_name, col_type in entry["columns"] if col_type == "cite"] + (
        ["cite"] if entry.get("cite") else []
    )


def primary_cite_column(cite_cols: Sequence[str]) -> str | None:
    """The citation column a row's own citations chain through: `cite`, or its only citation column."""
    return "cite" if "cite" in cite_cols else (cite_cols[0] if len(cite_cols) == 1 else None)


def row_parent(cite_cols: Sequence[str], values: Mapping[str, Any]) -> str | None:
    """The parent citation of a citation into a row: the one reference in its primary citation column, or None."""
    col = primary_cite_column(cite_cols)
    val = values.get(col) if col is not None else None
    return val if isinstance(val, str) else (val[0] if isinstance(val, list) and len(val) == 1 and isinstance(val[0], str) else None)


def layer_columns(entry: Mapping[str, Any]) -> list[str]:
    """Public column order of a layer: carried source keys, then tool columns, then laceleaf's own."""
    key_names = [col_name for col_name, _ in entry.get("source_keys", ())]
    names = key_names + [col_name for col_name, _ in entry["columns"]] + ["unit_ref", "input_unit_ref"]
    if entry["cite"]:
        names.append("cite")
    return names + ["made_by", "key"]


_TYPE_LOCAL = threading.local()


def _type_con() -> duckdb.DuckDBPyConnection:
    con: duckdb.DuckDBPyConnection | None = getattr(_TYPE_LOCAL, "con", None)
    if con is None:
        con = duck.connect(":memory:", threads=1, offline=True)
        duck.lock_external_access(con)
        _TYPE_LOCAL.con = con
    return con


@functools.lru_cache(maxsize=256)
def duck_to_arrow(duck_type: str) -> pa.DataType:
    """Convert a stored DuckDB type string (from a table key or file unit) to a PyArrow type via DuckDB."""
    norm = duck_type.strip()
    if norm == '"NULL"':
        return pa.string()
    if norm in TYPES:
        return TYPES[norm][1]
    upper = norm.upper()
    if upper in TYPES:
        return TYPES[upper][1]
    con = _type_con()
    try:
        parsed = con.sqltype(norm)
        expr: Any = [duckdb.ConstantExpression(None).cast(parsed)]
        arrow_type: pa.DataType = con.values(expr).to_arrow_table().schema.field(0).type
        return arrow_type
    except duckdb.Error as exc:
        raise LaceleafError("invalid_argument", f"unsupported DuckDB type {duck_type!r}: {exc}") from None


@functools.lru_cache(maxsize=256)
def canonical_duck_type(duck_type: str) -> str:
    """DuckDB's own spelling of a SQL type string, so `INT8` and `BIGINT`, or `TIMESTAMPTZ` and
    `TIMESTAMP WITH TIME ZONE`, compare equal."""
    try:
        return str(_type_con().sqltype(duck_type.strip()))
    except duckdb.Error as exc:
        raise LaceleafError("invalid_argument", f"unsupported DuckDB type {duck_type!r}: {exc}") from None


_ARROW_TO_DUCK_FAST: dict[pa.DataType, str] = {
    pa.string(): "VARCHAR",
    pa.large_string(): "VARCHAR",
    pa.string_view(): "VARCHAR",
    pa.int8(): "TINYINT",
    pa.int16(): "SMALLINT",
    pa.int32(): "INTEGER",
    pa.int64(): "BIGINT",
    pa.uint8(): "UTINYINT",
    pa.uint16(): "USMALLINT",
    pa.uint32(): "UINTEGER",
    pa.uint64(): "UBIGINT",
    pa.float32(): "FLOAT",
    pa.float64(): "DOUBLE",
    pa.bool_(): "BOOLEAN",
    pa.binary(): "BLOB",
    pa.large_binary(): "BLOB",
    pa.binary_view(): "BLOB",
    pa.date32(): "DATE",
    pa.date64(): "DATE",
    pa.time32("s"): "TIME",
    pa.time32("ms"): "TIME",
    pa.time64("us"): "TIME",
    pa.time64("ns"): "TIME_NS",
    pa.timestamp("s"): "TIMESTAMP_S",
    pa.timestamp("ms"): "TIMESTAMP_MS",
    pa.timestamp("us"): "TIMESTAMP",
    pa.timestamp("ns"): "TIMESTAMP_NS",
    pa.timestamp("s", tz="UTC"): "TIMESTAMP WITH TIME ZONE",
    pa.timestamp("ms", tz="UTC"): "TIMESTAMP WITH TIME ZONE",
    pa.timestamp("us", tz="UTC"): "TIMESTAMP WITH TIME ZONE",
    pa.timestamp("ns", tz="UTC"): "TIMESTAMPTZ_NS",
    pa.null(): '"NULL"',
}
_PRIMITIVE_FAST_CLASSES: frozenset[type] = frozenset(type(t) for t in _ARROW_TO_DUCK_FAST)


def _arrow_to_duck_duckdb(arrow_type: pa.DataType) -> str:
    con = _type_con()
    try:
        return str(con.from_arrow(pa.schema([("x", arrow_type)]).empty_table()).types[0])
    except (duckdb.Error, pa.ArrowException, TypeError, ValueError) as exc:
        raise LaceleafError("invalid_argument", f"unsupported Arrow column type {arrow_type!r}: {exc}") from None


def arrow_to_duck(arrow_type: pa.DataType) -> str:
    """Convert a PyArrow DataType to its canonical DuckDB SQL type string."""
    if not isinstance(arrow_type, pa.DataType):
        raise LaceleafError("invalid_argument", f"unsupported Arrow column type {arrow_type!r}: expected pyarrow.DataType")
    if type(arrow_type) in _PRIMITIVE_FAST_CLASSES:
        fast = _ARROW_TO_DUCK_FAST.get(arrow_type)
        if fast is not None:
            return fast
    return _arrow_to_duck_duckdb(arrow_type)


def col_arrow_type(col_type: str) -> pa.DataType:
    """Resolve a declared Laceleaf column type name (built-in or DuckDB SQL type string) to a PyArrow DataType."""
    if col_type in TYPES:
        return TYPES[col_type][1]
    return duck_to_arrow(col_type)


def q(name: object) -> str:
    """Quote an SQL identifier."""
    return '"' + str(name).replace('"', '""') + '"'


def lit(value: object) -> str:
    """Quote an SQL string literal."""
    return "'" + str(value).replace("'", "''") + "'"


def empty_select(schema: pa.Schema) -> str:
    """A SELECT with the schema's columns and no rows."""
    fast_cols: list[str] = []
    for field in schema:
        if field.metadata or type(field.type) not in _PRIMITIVE_FAST_CLASSES:
            break
        duck_type = _ARROW_TO_DUCK_FAST.get(field.type)
        if duck_type is None:
            break
        fast_cols.append(f"NULL::{duck_type} AS {q(field.name)}")
    else:
        return f"SELECT {', '.join(fast_cols)} WHERE false"
    duck_types = _type_con().from_arrow(schema.empty_table()).types
    cols = ", ".join(
        f"NULL::{duck_type} AS {q(field.name)}" for field, duck_type in zip(schema, duck_types, strict=True)
    )
    return f"SELECT {cols} WHERE false"


def _bindings_json_value(value: Any, active: set[int]) -> Any:
    if value is None:
        return None
    if isinstance(value, bool):
        return bool(value)
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise LaceleafError("invalid_argument", f"bindings values must be finite numbers, got {value!r}")
        return 0.0 if value == 0.0 else float(value)
    if isinstance(value, str):
        try:
            return str(ensure_utf8(value))
        except UnicodeEncodeError:
            raise LaceleafError("invalid_argument", "bindings string values must be valid UTF-8") from None
    if isinstance(value, Mapping):
        obj_id = id(value)
        if obj_id in active:
            raise LaceleafError("invalid_argument", "bindings cannot contain cyclic references")
        active.add(obj_id)
        try:
            out: dict[str, Any] = {}
            for k, v in value.items():
                if not isinstance(k, str):
                    raise LaceleafError("invalid_argument", f"bindings keys must be strings, not {k!r}")
                try:
                    key_str = str(ensure_utf8(k))
                except UnicodeEncodeError:
                    raise LaceleafError("invalid_argument", "bindings keys must be valid UTF-8") from None
                out[key_str] = _bindings_json_value(v, active)
            return out
        finally:
            active.discard(obj_id)
    if isinstance(value, (list, tuple)):
        obj_id = id(value)
        if obj_id in active:
            raise LaceleafError("invalid_argument", "bindings cannot contain cyclic references")
        active.add(obj_id)
        try:
            return [_bindings_json_value(item, active) for item in value]
        finally:
            active.discard(obj_id)
    raise LaceleafError("invalid_argument", f"bindings values must be JSON-serializable, got {type(value).__name__}")


def normalize_bindings(bindings: Any, columns: Collection[str] | None = None) -> dict[str, Any]:
    """Validate and deep-copy table/view/layer `bindings` metadata into plain JSON-serializable dicts.

    When `columns` is provided, known column references (such as `bindings["point"]` when a string, or
    `entry["column"]` on a dict entry carrying `"kind"` or keyed by `"point"`) must name an existing column.
    """
    if bindings is None:
        return {}
    if not isinstance(bindings, Mapping):
        raise LaceleafError("invalid_argument", f"bindings must be a mapping or None, not {type(bindings).__name__}")
    active: set[int] = {id(bindings)}
    normalized: dict[str, Any] = {}
    for k, v in bindings.items():
        if not isinstance(k, str) or not k.strip():
            raise LaceleafError("invalid_argument", f"bindings key must be a non-empty string, not {k!r}")
        try:
            key_str = str(ensure_utf8(k))
        except UnicodeEncodeError:
            raise LaceleafError("invalid_argument", "bindings keys must be valid UTF-8") from None
        normalized[key_str] = _bindings_json_value(v, active)
    if columns is not None:
        col_set = set(columns)
        for key, entry in normalized.items():
            if key == "point" and isinstance(entry, str):
                if entry not in col_set:
                    raise LaceleafError(
                        "invalid_argument",
                        f"bindings['point'] names unknown column {entry!r}; available columns: {sorted(col_set)}",
                    )
            elif isinstance(entry, dict) and isinstance(entry.get("column"), str) and ("kind" in entry or key == "point"):
                col = entry["column"]
                if col not in col_set:
                    raise LaceleafError(
                        "invalid_argument",
                        f"bindings[{key!r}]['column'] names unknown column {col!r}; available columns: {sorted(col_set)}",
                    )
    return normalized


def prune_bindings(bindings: Mapping[str, Any], columns: Collection[str]) -> dict[str, Any]:
    """Return a copy of `bindings` with any known column-ref entries pointing outside `columns` dropped."""
    col_set = set(columns)
    out: dict[str, Any] = {}
    for key, entry in bindings.items():
        if key == "point" and isinstance(entry, str):
            if entry not in col_set:
                continue
        elif isinstance(entry, Mapping) and isinstance(entry.get("column"), str) and ("kind" in entry or key == "point"):
            if entry["column"] not in col_set:
                continue
        out[key] = json.loads(json.dumps(entry))
    return out
