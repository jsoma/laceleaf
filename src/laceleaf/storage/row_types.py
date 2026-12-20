"""Core schema, type inference, row hashing, Arrow conversion, and SQL validation helpers."""
from __future__ import annotations

import contextlib
import datetime
import decimal
import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import duckdb
import pyarrow as pa

from ..errors import LaceleafError
from ..schema import POINT_DUCK_TYPE, Point, duck_to_arrow
from .catalog import RelationDescriptor

MAX_PARTS: int = 32
_ROW_HASH: str = "_laceleaf_hash"
_ROW_SEQ: str = "_laceleaf_seq"
_ROW_DELETED: str = "_laceleaf_deleted"
_INT_DUCK_TYPES: frozenset[str] = frozenset({"TINYINT", "SMALLINT", "INTEGER", "INT", "BIGINT", "HUGEINT"})
_NULL_DUCK_TYPE: str = '"NULL"'
_UNFILLED_DROPPABLE_COLS: frozenset[str] = frozenset({"file", "page", "clip_step", "clip_t0", "clip_t1", "unit_id"})
_SCALAR_TYPE_RULES: tuple[tuple[type | tuple[type, ...], type | tuple[type, ...], str], ...] = (
    (bool, (), "BOOLEAN"),
    (int, bool, "BIGINT"),
    ((int, float), bool, "DOUBLE"),
    (decimal.Decimal, (), "DECIMAL(38,10)"),
    (datetime.date, datetime.datetime, "DATE"),
    (datetime.time, (), "TIME"),
    ((bytes, bytearray), (), "BLOB"),
    (Point, (), POINT_DUCK_TYPE),
)


def _contains_point(val: Any) -> bool:
    if isinstance(val, Point):
        return True
    if isinstance(val, (list, tuple)):
        return any(_contains_point(item) for item in val)
    return False


def _normalize_point_value(val: Any) -> Any:
    if isinstance(val, Point):
        return val.to_dict()
    if isinstance(val, list):
        return [_normalize_point_value(item) for item in val] if any(_contains_point(item) for item in val) else val
    if isinstance(val, tuple):
        return tuple(_normalize_point_value(item) for item in val) if any(_contains_point(item) for item in val) else val
    return val


def _is_meta_descriptor(name: str) -> bool:
    return name.startswith("_laceleaf") and name != "_laceleaf_citations"


def _check_user_columns(cols: Sequence[str]) -> None:
    reserved = [c for c in cols if c.lower() == "unit_ref" or c.lower().startswith("_laceleaf")]
    if reserved:
        raise LaceleafError(
            "invalid_argument",
            f"column name(s) {', '.join(reserved)} are reserved by laceleaf (unit_ref or _laceleaf*): rename yours, for "
            f"example to row_id or source_ref. laceleaf adds its own unit_ref to every row; read it back with "
            f"b['<name>'].rows() or b.sql('SELECT unit_ref, ... FROM <name>')",
        )


def _is_null_duck_type(dtype_name: str) -> bool:
    return dtype_name.strip().upper() == _NULL_DUCK_TYPE


def _core_duck_to_arrow(dtype_name: str) -> pa.DataType:
    if _is_null_duck_type(dtype_name):
        return pa.null()
    return duck_to_arrow(dtype_name)


def _infer_non_null_duck_type(non_null: Sequence[Any]) -> str:
    if all(isinstance(v, datetime.datetime) for v in non_null):
        return "TIMESTAMPTZ" if any(v.tzinfo is not None for v in non_null) else "TIMESTAMP"
    for inc, exc, duck_type in _SCALAR_TYPE_RULES:
        if all(isinstance(v, inc) and (not exc or not isinstance(v, exc)) for v in non_null):
            return duck_type
    if all(isinstance(v, list) for v in non_null):
        flat = [item for lst in non_null for item in lst if item is not None]
        elem_type = _infer_duck_type(flat) if flat else "VARCHAR"
        return f"{elem_type}[]"
    return "VARCHAR"


def _infer_duck_type(values: Sequence[Any]) -> str:
    non_null = [v for v in values if v is not None]
    if not non_null:
        return _NULL_DUCK_TYPE
    return _infer_non_null_duck_type(non_null)


def _visible_schema(desc: RelationDescriptor) -> tuple[tuple[str, str], ...]:
    """Public column order: derived layers lead with carried source keys and tool columns, then `unit_ref`."""
    if desc.policy == "derived":
        return (*desc.schema, ("unit_ref", "VARCHAR"))
    return (("unit_ref", "VARCHAR"), *desc.schema)


def _source_from_unit_ref_sql(col: str = "input_unit_ref") -> str:
    return (
        f"CASE WHEN starts_with(split_part({col}, ':', 1), '_files__') "
        f"THEN substr(split_part({col}, ':', 1), 9) "
        f"ELSE split_part({col}, ':', 1) END"
    )


def _carries_file_key(desc: RelationDescriptor) -> bool:
    sk = desc.meta.get("source_keys")
    if not isinstance(sk, (list, tuple)):
        return False
    has_sk = any((isinstance(k, (list, tuple)) and k and k[0] == "file") or k == "file" for k in sk)
    return has_sk and any(c == "file" for c, _ in desc.schema)


def _entity_prefix(unit_ref: str) -> str:
    head, sep, _ = unit_ref.rpartition(".")
    return head if sep else unit_ref


def _hashable_key(val: Any) -> Any:
    if val is None:
        return None
    try:
        hash(val)
        return val
    except TypeError:
        return None


def _resolve_col_type(
    col: str,
    rows: Sequence[Mapping[str, Any]],
    explicit_type: str | None,
    forced: Mapping[str, str],
    existing_type: str | None = None,
) -> str:
    if existing_type is not None and not _is_null_duck_type(existing_type):
        return existing_type
    if col in forced:
        return forced[col]
    if explicit_type is not None and not _is_null_duck_type(explicit_type):
        return explicit_type.strip() if "(" in explicit_type else explicit_type.upper()
    return _infer_duck_type([r.get(col) for r in rows])


def _resolve_additive_keyed_schema(
    name: str,
    rows: Sequence[Mapping[str, Any]],
    existing: RelationDescriptor,
    *,
    row_cols: Sequence[str],
    explicit: Mapping[str, str],
    forced: Mapping[str, str],
    omittable_cols: Sequence[str],
) -> tuple[tuple[str, str], ...]:
    expected = [c for c, _ in existing.schema]
    seen_lower: dict[str, str] = {c.lower(): c for c in expected}
    new_cols: list[str] = []
    for c in (*row_cols, *explicit):
        low = c.lower()
        if low in seen_lower:
            if seen_lower[low] != c:
                raise LaceleafError(
                    "columns_differ",
                    f"relation {name!r} column {seen_lower[low]!r} conflicts with {c!r}",
                )
            continue
        seen_lower[low] = c
        new_cols.append(c)
    if rows:
        allowed_omit = set(omittable_cols) | set(existing.cite_columns)
        required_cols = (*expected, *new_cols)
        for r in rows:
            missing = [c for c in required_cols if c not in r and c not in allowed_omit]
            if missing:
                raise LaceleafError("columns_differ", f"relation {name!r} row is missing column(s) {missing}")
    else:
        for c, t in existing.schema:
            if (
                c in explicit
                and not _is_null_duck_type(t)
                and not _is_null_duck_type(explicit[c])
                and explicit[c].upper() != t.upper()
            ):
                raise LaceleafError(
                    "type_mismatch",
                    f"column {c!r} of {name!r} has type {t}, cannot declare {explicit[c]}",
                )
    resolved_existing = [(c, _resolve_col_type(c, rows, explicit.get(c), forced, t)) for c, t in existing.schema]
    resolved_new = [(c, _resolve_col_type(c, rows, explicit.get(c), forced)) for c in new_cols]
    return tuple((*resolved_existing, *resolved_new))


def _resolve_fixed_existing_schema(
    name: str,
    rows: Sequence[Mapping[str, Any]],
    existing: RelationDescriptor,
    *,
    row_cols: Sequence[str],
    explicit: Mapping[str, str],
    forced: Mapping[str, str],
    omittable_cols: Sequence[str],
) -> tuple[tuple[str, str], ...]:
    expected = [c for c, _ in existing.schema]
    expected_set = set(expected)
    extra = [c for c in row_cols if c not in expected_set]
    if extra:
        raise LaceleafError("columns_differ", f"relation {name!r} has columns {expected}; unexpected column(s) {extra}")
    if rows:
        allowed_omit = set(omittable_cols) | set(existing.cite_columns)
        for r in rows:
            missing = [c for c in expected if c not in r and c not in allowed_omit]
            if missing:
                raise LaceleafError("columns_differ", f"relation {name!r} row is missing column(s) {missing}")
    return tuple((c, _resolve_col_type(c, rows, explicit.get(c), forced, t)) for c, t in existing.schema)


def _is_compatible_derived_type(
    ex_name: str,
    ex_type: str,
    new_name: str,
    explicit_t: str,
    cite_set: set[str],
) -> bool:
    if ex_name != new_name:
        return False
    if ex_type.upper() == explicit_t.upper() or _is_null_duck_type(ex_type) or _is_null_duck_type(explicit_t):
        return True
    return ex_name in cite_set and {ex_type.upper(), explicit_t.upper()} <= {"VARCHAR", "VARCHAR[]"}


def _resolve_additive_derived_schema(
    name: str,
    rows: Sequence[Mapping[str, Any]],
    existing: RelationDescriptor,
    *,
    row_cols: Sequence[str],
    explicit: Mapping[str, str],
    forced: Mapping[str, str],
    omittable_cols: Sequence[str],
) -> tuple[tuple[str, str], ...]:
    existing_by_lower = {c.lower(): (c, t) for c, t in existing.schema}
    cite_set = set(omittable_cols) | set(existing.cite_columns)
    allowed_lower = set(existing_by_lower) | {c.lower() for c in explicit}
    unknown = [c for c in row_cols if c.lower() not in allowed_lower]
    if unknown:
        expected = [c for c, _ in existing.schema]
        raise LaceleafError("columns_differ", f"relation {name!r} has columns {expected}; unexpected column(s) {unknown}")
    ordered: list[tuple[str, str]] = []
    seen_lower: set[str] = set()
    for c, explicit_t in explicit.items():
        low = c.lower()
        if low in seen_lower:
            continue
        seen_lower.add(low)
        if low in existing_by_lower:
            ex_name, ex_type = existing_by_lower[low]
            if not _is_compatible_derived_type(ex_name, ex_type, c, explicit_t, cite_set):
                raise LaceleafError(
                    "columns_differ",
                    f"relation {name!r} column {ex_name!r} has type {ex_type}; cannot change to {c!r} ({explicit_t})",
                )
            ordered.append((ex_name, _resolve_col_type(ex_name, rows, explicit_t, forced, ex_type)))
        else:
            ordered.append((c, _resolve_col_type(c, rows, explicit_t, forced)))
    for ex_name, ex_type in existing.schema:
        low = ex_name.lower()
        if low in seen_lower:
            continue
        if existing.meta.get("filled") is False and ex_name in _UNFILLED_DROPPABLE_COLS:
            continue
        seen_lower.add(low)
        ordered.append((ex_name, _resolve_col_type(ex_name, rows, None, forced, ex_type)))
    return tuple(ordered)


def _resolve_schema(
    name: str,
    rows: Sequence[Mapping[str, Any]],
    existing: RelationDescriptor | None,
    *,
    extra_schema: Mapping[str, str] | None = None,
    leading_cols: Sequence[str] = (),
    forced_types: Mapping[str, str] | None = None,
    omittable_cols: Sequence[str] = (),
    allow_new_columns: bool = False,
) -> tuple[tuple[str, str], ...]:
    row_cols = list(dict.fromkeys(c for r in rows for c in r))
    _check_user_columns(row_cols)
    if extra_schema:
        _check_user_columns(list(extra_schema))

    forced = forced_types or {}
    explicit = extra_schema or {}
    if existing is not None:
        if not allow_new_columns:
            return _resolve_fixed_existing_schema(
                name, rows, existing, row_cols=row_cols, explicit=explicit, forced=forced, omittable_cols=omittable_cols
            )
        if existing.policy != "derived":
            return _resolve_additive_keyed_schema(
                name, rows, existing, row_cols=row_cols, explicit=explicit, forced=forced, omittable_cols=omittable_cols
            )
        return _resolve_additive_derived_schema(
            name, rows, existing, row_cols=row_cols, explicit=explicit, forced=forced, omittable_cols=omittable_cols
        )

    col_names = list(dict.fromkeys((*leading_cols, *row_cols, *explicit)))
    _check_user_columns(col_names)
    return tuple((c, _resolve_col_type(c, rows, explicit.get(c), forced)) for c in col_names)


def _normalize_key(raw: Any, n_keys: int) -> tuple[Any, ...]:
    if n_keys > 1:
        if isinstance(raw, (tuple, list)) and len(raw) == n_keys:
            return tuple(raw)
        raise LaceleafError("invalid_argument", f"composite key requires a {n_keys}-tuple, got {raw!r}")
    return (raw,)


def _row_hash(row: Mapping[str, Any], cols: Sequence[str]) -> str:
    payload = [[c, _normalize_point_value(row.get(c))] for c in cols]
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class RawArrowValue:
    """Lossless 1-element Arrow wrapper for values outside Python's native scalar range (e.g., date32 past 9999)."""

    __slots__ = ("array", "token")

    def __init__(self, array: pa.Array, token: str) -> None:
        self.array = array
        self.token = token

    def __str__(self) -> str:
        return self.token

    def __repr__(self) -> str:
        return f"RawArrowValue({self.token!r})"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, RawArrowValue) and self.array.equals(other.array)

    def __hash__(self) -> int:
        return hash((str(self.array.type), self.token))


def _raw_arrow_token(cell: pa.Array) -> str:
    try:
        tok = cell.cast(pa.string())[0].as_py()
    except (pa.ArrowInvalid, pa.ArrowNotImplementedError, OverflowError, ValueError):
        tok = None
    if tok is not None:
        return str(tok)
    sink = pa.BufferOutputStream()
    with pa.ipc.new_stream(sink, pa.schema([("v", cell.type)])) as writer:
        writer.write_batch(pa.record_batch([cell], names=["v"]))
    return hashlib.sha256(sink.getvalue().to_pybytes()).hexdigest()


def _canonicalize_raw_arrow(val: RawArrowValue, pa_type: pa.DataType) -> Any:
    arr = val.array
    if arr.type != pa_type:
        try:
            arr = arr.cast(pa_type)
        except (pa.ArrowInvalid, pa.ArrowNotImplementedError, OverflowError, ValueError) as exc:
            raise LaceleafError("type_mismatch", f"cannot convert value to {pa_type}: {exc}") from None
    try:
        return arr[0].as_py()
    except (OverflowError, ValueError):
        return RawArrowValue(arr, _raw_arrow_token(arr))


def arrow_to_row_list(
    tbl: pa.Table,
    *,
    col_types: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Convert an Arrow table to row dicts, wrapping only unrepresentable cells losslessly in `RawArrowValue`."""
    if tbl.num_rows == 0:
        return []
    try:
        return tbl.to_pylist()
    except (OverflowError, ValueError):
        pass
    cols: dict[str, list[Any]] = {}
    for name in tbl.column_names:
        col = tbl.column(name).combine_chunks()
        target_type = _core_duck_to_arrow(col_types[name]) if (col_types and name in col_types) else None
        if target_type is not None and col.type != target_type:
            with contextlib.suppress(pa.ArrowInvalid, pa.ArrowNotImplementedError, OverflowError, ValueError):
                col = col.cast(target_type)
        try:
            cols[name] = col.to_pylist()
        except (OverflowError, ValueError):
            null_flags = col.is_null().to_pylist()
            try:
                tokens: list[str | None] | None = col.cast(pa.string()).to_pylist()
            except (pa.ArrowInvalid, pa.ArrowNotImplementedError):
                tokens = None
            vals: list[Any] = []
            for i, is_null in enumerate(null_flags):
                if is_null:
                    vals.append(None)
                    continue
                try:
                    vals.append(col[i].as_py())
                    continue
                except (OverflowError, ValueError):
                    pass
                cell = col.slice(i, 1)
                tok = tokens[i] if tokens is not None else None
                vals.append(RawArrowValue(cell, str(tok) if tok is not None else _raw_arrow_token(cell)))
            cols[name] = vals
    names = list(cols)
    return [{name: cols[name][i] for name in names} for i in range(tbl.num_rows)]


def _contains_aware_time(pa_type: pa.DataType, values: Iterable[Any]) -> bool:
    if pa.types.is_time(pa_type):
        return any(isinstance(v, datetime.time) and v.tzinfo is not None for v in values)
    if pa.types.is_list(pa_type) or pa.types.is_large_list(pa_type) or pa.types.is_fixed_size_list(pa_type):
        elem = pa_type.value_type
        return any(isinstance(v, (list, tuple)) and _contains_aware_time(elem, v) for v in values)
    return False


def _rows_to_arrow(
    name: str,
    rows: Sequence[Mapping[str, Any]],
    col_specs: Sequence[tuple[str, str]],
) -> pa.Table:
    arrays: dict[str, pa.Array] = {}
    for col, dtype_name in col_specs:
        pa_type = _core_duck_to_arrow(dtype_name)
        vals = [_normalize_point_value(r.get(col)) for r in rows]
        if pa.types.is_integer(pa_type) and any(isinstance(v, (float, bool)) for v in vals if v is not None):
            raise LaceleafError("type_mismatch", f"column {col!r} of {name!r} expects {dtype_name}, got non-integer value")
        if _contains_aware_time(pa_type, vals):
            raise LaceleafError(
                "type_mismatch",
                f"column {col!r} of {name!r} expects naive {dtype_name}, got offset-aware datetime.time",
            )
        try:
            if any(isinstance(v, RawArrowValue) for v in vals):
                pieces = [
                    (v.array if v.array.type == pa_type else v.array.cast(pa_type))
                    if isinstance(v, RawArrowValue)
                    else pa.array([v], type=pa_type)
                    for v in vals
                ]
                arrays[col] = pa.concat_arrays(pieces) if pieces else pa.array([], type=pa_type)
            else:
                arrays[col] = pa.array(vals, type=pa_type)
        except (pa.ArrowInvalid, pa.ArrowTypeError, ValueError, TypeError) as exc:
            raise LaceleafError(
                "type_mismatch", f"column {col!r} of {name!r} does not match declared type {dtype_name}: {exc}"
            ) from None
    return pa.table(arrays)


def _validate_single_select(con: duckdb.DuckDBPyConnection, sql: str) -> str:
    try:
        stmts = con.extract_statements(sql)
    except duckdb.Error as exc:
        raise LaceleafError("invalid_sql", f"invalid view SQL: {exc}") from None
    if len(stmts) != 1 or stmts[0].type != duckdb.StatementType.SELECT:
        raise LaceleafError("invalid_sql", "view SQL must be a single SELECT statement")
    return stmts[0].query.rstrip().rstrip(";").rstrip()
