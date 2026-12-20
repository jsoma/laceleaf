"""Table ingestion coercion (CSV / Parquet / JSONL / Arrow / DuckDB / DataFrame) for `Bucket.add_table`."""
from __future__ import annotations

import codecs
import datetime as dt
import decimal
import tempfile
from collections.abc import Callable, Generator, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import UnionType
from typing import Any, Union, cast, get_args, get_origin

import duckdb
import pyarrow as pa

from .. import duck
from ..core.engine import arrow_to_row_list
from ..errors import LaceleafError
from ..media.textenc import codec_for_label, legacy_codec
from ..schema import POINT_DUCK_TYPE, TYPES, arrow_to_duck, canonical_duck_type, duck_to_arrow, lit
from ..units import Citation, Point

type TableRowsInput = str | Path | pa.Table | duckdb.DuckDBPyRelation | Sequence[Mapping[str, Any]]
type ColumnTypesSpec = Mapping[str, Any]

_PY_TO_DUCK: dict[type[Any], str] = {
    str: "VARCHAR",
    int: "BIGINT",
    float: "DOUBLE",
    bool: "BOOLEAN",
    bytes: "BLOB",
    decimal.Decimal: "DECIMAL(38,10)",
    dt.date: "DATE",
    dt.time: "TIME",
    dt.datetime: "TIMESTAMP",
    Point: POINT_DUCK_TYPE,
}


@dataclass(frozen=True, slots=True)
class _ListSpec:
    elem: Any
    duck: str


def _same_column_type(stored: str, other: str) -> bool:
    """Whether two DuckDB type strings name the same type; an all-NULL (`"NULL"`) column matches any type."""
    types = {canonical_duck_type(t) for t in (stored, other)}
    return len(types) == 1 or '"NULL"' in types




def _holds_interval(t: pa.DataType) -> bool:
    if pa.types.is_interval(t) or pa.types.is_duration(t):
        return True
    if pa.types.is_list(t) or pa.types.is_large_list(t) or pa.types.is_fixed_size_list(t):
        return _holds_interval(t.value_type)
    if pa.types.is_map(t):
        return _holds_interval(t.key_type) or _holds_interval(t.item_type)
    if pa.types.is_struct(t):
        return any(_holds_interval(t.field(i).type) for i in range(t.num_fields))
    return False


def check_storable(table: str, schema: Mapping[str, str]) -> None:
    """Refuse, before anything is written, a column whose type the Parquet storage cannot hold: INTERVAL (an Arrow
    `duration` or interval), also inside a list, map or struct."""
    for col, col_type in schema.items():
        if _holds_interval(duck_to_arrow(col_type)):
            raise LaceleafError(
                "invalid_argument",
                f"column {col!r} of {table!r} has type {col_type}, which laceleaf cannot store; convert durations to a "
                "number of seconds (or another unit you name in the column) or to a string first",
            )


def _unwrap_optional(spec: Any) -> Any:
    origin = get_origin(spec)
    if origin in (Union, UnionType):
        non_none = [arg for arg in get_args(spec) if arg is not type(None)]
        if len(non_none) == 1:
            return non_none[0]
    return spec


def _parse_py_type(spec: Any) -> tuple[str, Any] | None:
    """Resolve a Python scalar or (nested) list type annotation to `(duck_type, coercion_spec)`."""
    inner = _unwrap_optional(spec)
    if isinstance(inner, type) and inner in _PY_TO_DUCK:
        return _PY_TO_DUCK[inner], inner
    origin = get_origin(inner)
    if origin in (list, Sequence):
        args = get_args(inner)
        if len(args) == 1:
            elem = _parse_py_type(args[0])
            if elem is not None:
                elem_duck, elem_spec = elem
                duck_type = f"{elem_duck}[]"
                return duck_type, _ListSpec(elem=elem_spec, duck=duck_type)
    return None


def _parse_types_spec(types: ColumnTypesSpec | None) -> tuple[dict[str, str], list[str], dict[str, Any]]:
    """Convert `types={col: PythonType}` into `(duck_schema, cite_columns, py_types)`."""
    if not types:
        return {}, [], {}
    duck_schema: dict[str, str] = {}
    cite_cols: list[str] = []
    py_types: dict[str, Any] = {}
    for col, spec in types.items():
        inner = _unwrap_optional(spec)
        if inner is Citation:
            duck_schema[col] = "VARCHAR"
            cite_cols.append(col)
            py_types[col] = Citation
        elif (
            get_origin(inner) in (list, Sequence)
            and len(get_args(inner)) == 1
            and _unwrap_optional(get_args(inner)[0]) is Citation
        ):
            duck_schema[col] = "VARCHAR[]"
            cite_cols.append(col)
            py_types[col] = list[Citation]
        elif (parsed := _parse_py_type(inner)) is not None:
            duck_type, py_spec = parsed
            duck_schema[col] = duck_type
            py_types[col] = py_spec
        elif isinstance(spec, pa.DataType):
            duck_type = arrow_to_duck(spec)
            duck_schema[col] = duck_type
            py_types[col] = duck_type
        elif isinstance(spec, str):
            stripped = spec.strip()
            norm = canonical_duck_type(TYPES[stripped][0] if stripped in ("list[str]", "list[float]", "point") else stripped)
            duck_schema[col] = norm
            py_types[col] = Point if stripped == "point" else norm
        else:
            raise LaceleafError(
                "invalid_argument",
                f"unsupported column type {spec!r} for {col!r}; expected one of: "
                "str, int, float, bool, bytes, Decimal, date, time, datetime, "
                "laceleaf.Point, list[T], laceleaf.Citation, list[laceleaf.Citation], PyArrow DataType, or DuckDB SQL type",
            )
    return duck_schema, cite_cols, py_types


def _infer_citation_types(rows: Sequence[Mapping[str, Any]], declared: Mapping[str, Any]) -> dict[str, Any]:
    """Return `{col: Citation | list[Citation]}` for undeclared columns whose values are `Citation` objects.

    Scans every row. None and empty lists are neutral; any other value next to a `Citation` is a type mismatch.
    """
    found: dict[str, Any] = {}
    for rec in rows:
        for col, val in rec.items():
            if col in declared or not _has_citation(val):
                continue
            found[col] = list[Citation] if isinstance(val, (list, tuple)) else Citation
    for col, spec in found.items():
        for rec in rows:
            val = rec.get(col)
            if val is None:
                continue
            if spec is Citation:
                ok = isinstance(val, Citation)
            else:
                ok = isinstance(val, (list, tuple)) and all(v is None or isinstance(v, Citation) for v in val)
            if not ok:
                want = "a laceleaf.Citation" if spec is Citation else "a list of laceleaf.Citation"
                raise LaceleafError(
                    "type_mismatch",
                    f"column {col!r} holds citations, so every value must be {want} or None; got {val!r}",
                )
    return found


def _has_citation(val: Any) -> bool:
    if isinstance(val, Citation):
        return True
    if isinstance(val, (list, tuple)):
        return any(_has_citation(item) for item in val)
    return False


def _has_point(val: Any) -> bool:
    if isinstance(val, Point):
        return True
    if isinstance(val, (list, tuple)):
        return any(_has_point(item) for item in val)
    return False


def _infer_point_types(rows: Sequence[Mapping[str, Any]], declared: Mapping[str, Any]) -> dict[str, Any]:
    """Return `{col: Point | list[Point]}` for undeclared columns whose values are `Point` objects.

    Scans every row. None and empty lists are neutral; any other value next to a `Point` is a type mismatch.
    """
    found: dict[str, Any] = {}
    for rec in rows:
        for col, val in rec.items():
            if col in declared or not _has_point(val):
                continue
            found[col] = list[Point] if isinstance(val, (list, tuple)) else Point
    for col, spec in found.items():
        for rec in rows:
            val = rec.get(col)
            if val is None:
                continue
            if spec is Point:
                ok = isinstance(val, Point)
            else:
                ok = isinstance(val, (list, tuple)) and all(v is None or isinstance(v, Point) for v in val)
            if not ok:
                want = "a laceleaf.Point" if spec is Point else "a list of laceleaf.Point"
                raise LaceleafError(
                    "type_mismatch",
                    f"column {col!r} holds points, so every value must be {want} or None; got {val!r}",
                )
    return found


def _existing_point_py_types(
    existing_schema: Mapping[str, str] | None,
    declared_py_types: Mapping[str, Any],
) -> dict[str, Any]:
    if not existing_schema:
        return {}
    point_list_duck = f"{POINT_DUCK_TYPE}[]"
    extra: dict[str, Any] = {}
    for col, dtype in existing_schema.items():
        if col in declared_py_types or dtype.strip().upper() in ('"NULL"', "NULL"):
            continue
        norm = canonical_duck_type(dtype)
        if norm == POINT_DUCK_TYPE:
            extra[col] = Point
        elif norm == point_list_duck:
            extra[col] = _ListSpec(elem=Point, duck=point_list_duck)
    return extra


def _validate_point_entry(col: str, val: Any) -> dict[str, float]:
    if isinstance(val, Point):
        return val.to_dict()
    if isinstance(val, Mapping) and len(val) == 2 and "lat" in val and "lon" in val:
        try:
            return Point(val["lat"], val["lon"]).to_dict()
        except LaceleafError as exc:
            raise LaceleafError("invalid_argument", f"column {col!r} has invalid Point {val!r}: {exc.message}") from None
    raise LaceleafError("invalid_argument", f"column {col!r} has invalid Point {val!r}")


def _validate_inferred_point_rows(
    rows: list[dict[str, Any]],
    inferred: Mapping[str, str],
) -> list[dict[str, Any]]:
    """Validate WGS-84 bounds & finiteness on untyped Arrow/Parquet/DuckDB `Point` and `list[Point]` columns."""
    if not rows or not inferred:
        return rows
    point_list_duck = f"{POINT_DUCK_TYPE}[]"
    scalar_cols: list[str] = []
    list_cols: list[str] = []
    for col, dtype in inferred.items():
        if dtype.strip().upper() in ('"NULL"', "NULL"):
            continue
        norm = canonical_duck_type(dtype)
        if norm == POINT_DUCK_TYPE:
            scalar_cols.append(col)
        elif norm == point_list_duck:
            list_cols.append(col)
    if not scalar_cols and not list_cols:
        return rows
    for rec in rows:
        for col in scalar_cols:
            val = rec.get(col)
            if val is not None:
                rec[col] = _validate_point_entry(col, val)
        for col in list_cols:
            val = rec.get(col)
            if val is not None:
                if not isinstance(val, (list, tuple)):
                    raise LaceleafError("invalid_argument", f"column {col!r} expects list of Point, got {val!r}")
                rec[col] = [None if item is None else _validate_point_entry(col, item) for item in val]
    return rows


def _coerce_bool(col: str, val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        low = val.strip().lower()
        if low in ("true", "1", "yes"):
            return True
        if low in ("false", "0", "no"):
            return False
    raise LaceleafError("type_mismatch", f"column {col!r} expects bool, got {val!r}")


def _coerce_int(col: str, val: Any) -> int:
    if isinstance(val, bool):
        raise LaceleafError("type_mismatch", f"column {col!r} expects int, got bool {val!r}")
    if isinstance(val, int):
        return val
    if isinstance(val, str):
        try:
            return int(val.strip())
        except ValueError:
            raise LaceleafError("type_mismatch", f"column {col!r} expects int, got {val!r}") from None
    raise LaceleafError("type_mismatch", f"column {col!r} expects int, got {val!r}")


def _coerce_float(col: str, val: Any) -> float:
    if isinstance(val, bool):
        raise LaceleafError("type_mismatch", f"column {col!r} expects float, got bool {val!r}")
    try:
        return float(val)
    except (ValueError, TypeError):
        raise LaceleafError("type_mismatch", f"column {col!r} expects float, got {val!r}") from None


def _coerce_bytes(col: str, val: Any) -> bytes:
    if isinstance(val, bytes):
        return val
    if isinstance(val, bytearray):
        return bytes(val)
    raise LaceleafError("type_mismatch", f"column {col!r} expects bytes, got {val!r}")


def _coerce_decimal(col: str, val: Any) -> decimal.Decimal:
    try:
        d = val if isinstance(val, decimal.Decimal) else decimal.Decimal(str(val))
    except (decimal.InvalidOperation, ValueError):
        raise LaceleafError("type_mismatch", f"column {col!r} expects Decimal, got {val!r}") from None
    norm = d.normalize()
    exp = norm.as_tuple().exponent
    if isinstance(exp, int) and exp < -10:
        raise LaceleafError("type_mismatch", f"column {col!r} Decimal {val!r} exceeds 10 fractional digits")
    return norm


def _coerce_date(col: str, val: Any) -> dt.date:
    if isinstance(val, dt.datetime):
        return val.date()
    if isinstance(val, dt.date):
        return val
    try:
        return dt.date.fromisoformat(str(val))
    except ValueError:
        raise LaceleafError("type_mismatch", f"column {col!r} expects date, got {val!r}") from None


def _coerce_time(col: str, val: Any) -> dt.time:
    if isinstance(val, dt.time):
        return val
    try:
        return dt.time.fromisoformat(str(val))
    except ValueError:
        raise LaceleafError("type_mismatch", f"column {col!r} expects time, got {val!r}") from None


def _coerce_datetime(col: str, val: Any) -> dt.datetime:
    if isinstance(val, dt.datetime):
        return val
    try:
        return dt.datetime.fromisoformat(str(val))
    except ValueError:
        raise LaceleafError("type_mismatch", f"column {col!r} expects datetime, got {val!r}") from None


def _coerce_point_table(col: str, val: Any) -> dict[str, float]:
    if isinstance(val, Point):
        return val.to_dict()
    if isinstance(val, Mapping) and len(val) == 2 and "lat" in val and "lon" in val:
        try:
            return Point(val["lat"], val["lon"]).to_dict()
        except LaceleafError as exc:
            raise LaceleafError("type_mismatch", f"column {col!r} expects laceleaf.Point, got {val!r}: {exc.message}") from None
    raise LaceleafError("type_mismatch", f"column {col!r} expects laceleaf.Point or {{'lat': ..., 'lon': ...}}, got {val!r}")


_SCALAR_COERCERS: dict[type[Any], Callable[[str, Any], Any]] = {
    str: lambda _col, val: str(val),
    bool: _coerce_bool,
    int: _coerce_int,
    float: _coerce_float,
    bytes: _coerce_bytes,
    decimal.Decimal: _coerce_decimal,
    dt.date: _coerce_date,
    dt.time: _coerce_time,
    dt.datetime: _coerce_datetime,
    Point: _coerce_point_table,
}


def _coerce_value(col: str, val: Any, spec: Any) -> Any:
    if val is None or spec is Citation or spec == list[Citation] or isinstance(spec, str):
        return val
    # Leave Citation objects intact so Core rejects them on non-citation columns instead of silently stringifying.
    if _has_citation(val):
        return val
    if isinstance(spec, _ListSpec):
        if not isinstance(val, (list, tuple)):
            raise LaceleafError("type_mismatch", f"column {col!r} expects list, got {val!r}")
        return [_coerce_value(col, item, spec.elem) for item in val]
    coercer = _SCALAR_COERCERS.get(spec)
    return coercer(col, val) if coercer is not None else val


def _csv_type_overrides(
    header_cols: set[str],
    py_types: Mapping[str, Any],
    existing_schema: Mapping[str, str] | None,
) -> dict[str, str]:
    csv_types: dict[str, str] = {}
    if existing_schema:
        for c, t in existing_schema.items():
            if c in header_cols and t.strip().upper() not in ('"NULL"', "NULL"):
                csv_types[c] = t
    for c, spec in py_types.items():
        if c in header_cols:
            if isinstance(spec, str):
                csv_types[c] = spec
            elif isinstance(spec, _ListSpec):
                csv_types[c] = spec.duck
            elif spec is Point:
                csv_types[c] = POINT_DUCK_TYPE
            else:
                csv_types[c] = "VARCHAR"
    return csv_types


_CSV_HEAD_BYTES = 256 * 1024


@contextmanager
def _utf8_csv(path: Path, encoding: str | None) -> Iterator[Path]:
    """Yield a UTF-8 copy of a CSV that is in another encoding (`encoding=`, or detected), else the CSV itself."""
    if encoding is not None:
        codec = codec_for_label(encoding)
        if codec is None:
            raise LaceleafError("invalid_argument", f"unknown encoding {encoding!r}")
    else:
        with path.open("rb") as stream:
            head = stream.read(_CSV_HEAD_BYTES)
        try:
            codecs.getincrementaldecoder("utf-8")().decode(head, final=len(head) < _CSV_HEAD_BYTES)
            codec = "utf-8"
        except UnicodeDecodeError:
            # Only a clearly non-Western encoding is switched to: Western code pages are named with encoding=.
            codec = legacy_codec(head) or "utf-8"
    if codecs.lookup(codec).name == "utf-8":
        yield path
        return
    with tempfile.TemporaryDirectory(prefix="laceleaf-csv-") as tmp:
        out = Path(tmp) / "utf8.csv"
        try:
            with path.open("r", encoding=codec, newline="") as src, out.open("w", encoding="utf-8", newline="") as dst:
                while chunk := src.read(1 << 20):
                    dst.write(chunk)
        except UnicodeDecodeError as exc:
            hint = "" if encoding is not None else "; pass encoding= to name it"
            raise LaceleafError("invalid_argument", f"{str(path)!r} is not valid {codec} text ({exc.reason}){hint}") from None
        yield out


def _read_csv_relation(
    con: duckdb.DuckDBPyConnection,
    csv_path: Path,
    *,
    infer_types: bool,
    py_types: Mapping[str, Any],
    existing_schema: Mapping[str, str] | None,
) -> duckdb.DuckDBPyRelation:
    src = lit(csv_path)
    if not infer_types:
        return con.sql(f"SELECT * FROM read_csv({src}, header=true, all_varchar=true)")
    # Peek CSV headers so types= only names columns actually present in the CSV (omitted sequence/cite ok).
    header_cols = set(con.sql(f"SELECT * FROM read_csv({src}, header=true, all_varchar=true) LIMIT 0").columns)
    csv_types = _csv_type_overrides(header_cols, py_types, existing_schema)
    if csv_types:
        forced = ", ".join(f"{lit(c)}: {lit(t)}" for c, t in csv_types.items())
        return con.sql(f"SELECT * FROM read_csv({src}, header=true, types={{{forced}}})")
    return con.sql(f"SELECT * FROM read_csv({src}, header=true)")


@contextmanager
def _read_table_file(
    path: Path,
    *,
    infer_types: bool,
    py_types: Mapping[str, Any],
    existing_schema: Mapping[str, str] | None,
    encoding: str | None = None,
) -> Iterator[duckdb.DuckDBPyRelation]:
    if not path.is_file():
        raise LaceleafError("not_found", f"input file {str(path)!r} does not exist")
    resolved = path.resolve()
    suffix = path.name.lower()
    from .. import offline as offline_mod

    eff_offline = offline_mod.is_offline()
    con = duck.connect(":memory:", offline=eff_offline)
    try:
        if encoding is not None and not suffix.endswith(".csv"):
            raise LaceleafError("invalid_argument", "encoding= applies only to .csv files")
        if suffix.endswith(".csv"):
            with _utf8_csv(resolved, encoding) as csv_path:
                csv_resolved = csv_path.resolve()
                if eff_offline:
                    duck.lock_external_access(con, allowed_paths=(csv_resolved,))
                rel = _read_csv_relation(
                    con, csv_resolved, infer_types=infer_types, py_types=py_types, existing_schema=existing_schema
                )
                yield rel
                return
        if eff_offline:
            duck.lock_external_access(con, allowed_paths=(resolved,))
        if suffix.endswith(".parquet"):
            rel = con.sql(f"SELECT * FROM read_parquet({lit(resolved)})")
        elif suffix.endswith(".jsonl") or suffix.endswith(".jsonl.gz"):
            rel = con.sql(f"SELECT * FROM read_json_auto({lit(resolved)}, sample_size=-1)")
        else:
            raise LaceleafError(
                "invalid_argument",
                f"unsupported table file format {path.name!r}; expected .csv, .parquet, .jsonl, or .jsonl.gz",
            )
        yield rel
    except duckdb.Error as exc:
        msg = str(exc)
        code = "type_mismatch" if ("Conversion Error" in msg or "Could not convert" in msg) else "invalid_argument"
        raise LaceleafError(code, f"failed to read {str(path)!r}: {msg}") from None
    finally:
        con.close()


_TABLE_BATCH_ROWS = 50_000


def _batch_size(width: int) -> int:
    # Bound the number of Python cells expanded at once for wide schemas.
    return min(_TABLE_BATCH_ROWS, max(1, 500_000 // max(1, width)))


def _coerce_table_input(
    rows: TableRowsInput,
    *,
    batch: bool,
    infer_types: bool,
    py_types: Mapping[str, Any],
    existing_schema: Mapping[str, str] | None = None,
    encoding: str | None = None,
) -> Generator[tuple[list[dict[str, Any]], dict[str, str]], None, None]:
    """Yield at least one batch, retaining the file schema even for empty input."""
    def coerce(batch: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not py_types:
            return batch
        return [
            {k: (_coerce_value(k, v, py_types[k]) if k in py_types else v) for k, v in rec.items()}
            for rec in batch
        ]

    if encoding is not None and not isinstance(rows, (str, Path)):
        raise LaceleafError("invalid_argument", "encoding= applies only to a .csv file path")
    with ExitStack() as stack:
        if isinstance(rows, (str, Path)):
            rows = stack.enter_context(_read_table_file(
                Path(rows), infer_types=infer_types, py_types=py_types, existing_schema=existing_schema, encoding=encoding
            ))
        if isinstance(rows, duckdb.DuckDBPyRelation):
            inferred = dict(zip(rows.columns, map(str, rows.types), strict=True))
            reader = rows.to_arrow_reader(_batch_size(len(inferred)))
        elif isinstance(rows, pa.Table) or hasattr(rows, "__arrow_c_stream__"):
            reader = pa.RecordBatchReader.from_stream(rows)
            inferred = {f.name: arrow_to_duck(f.type) for f in reader.schema}
        elif hasattr(rows, "to_dict") and hasattr(rows, "columns"):
            tbl = pa.Table.from_pandas(rows, preserve_index=False)
            reader = tbl.to_reader()
            inferred = {f.name: arrow_to_duck(f.type) for f in reader.schema}
        elif isinstance(rows, Sequence) and not isinstance(rows, (str, bytes, bytearray)):
            yield coerce([dict(r) for r in cast(Sequence[Mapping[str, Any]], rows)]), {}
            return
        else:
            raise LaceleafError("invalid_argument", f"unsupported rows input of type {type(rows).__name__}")

        with reader:
            if not batch:
                yield coerce(arrow_to_row_list(reader.read_all())), inferred
                return
            for table in _arrow_batches(reader, _batch_size(len(inferred))):
                yield coerce(arrow_to_row_list(table)), inferred


def _arrow_batches(reader: pa.RecordBatchReader, size: int) -> Iterator[pa.Table]:
    seen = False
    for record_batch in reader:
        # Book-length values can dwarf the cell-count budget. Slice before expanding to Python.
        bytes_per_row = max(1, record_batch.nbytes // max(1, record_batch.num_rows))
        step = min(size, max(1, (16 << 20) // bytes_per_row))
        for start in range(0, record_batch.num_rows, step):
            seen = True
            yield pa.Table.from_batches([record_batch.slice(start, step)])
    if not seen:
        yield pa.Table.from_batches([], schema=reader.schema)
