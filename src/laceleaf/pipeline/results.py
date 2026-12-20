"""Normalize tool results, validate their provenance and publish generated documents."""
from __future__ import annotations

import inspect
import mimetypes
import os
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
import pyarrow as pa

from ..core.engine import _ROW_DELETED, _ROW_HASH, _ROW_SEQ, Core, duckdb_ref
from ..core.spec import coerce_for, coerce_str
from ..errors import LaceleafError
from ..schema import duck_to_arrow, q
from ..storage.catalog import JsonValue, RelationDescriptor, Transaction
from ..storage.refs import page_ref, parse_file_unit, parse_region
from ..units import Box, Citation, Document, Result, TextSpan, Unit, _validate_region_text_span
from ..units.region_geometry import STRICT_CONTAINMENT_EPS, box_fully_inside
from . import documents
from .engine import _Pending
from .inputs import _IMMUTABLE_SCALARS, RowData

FETCH_ROWS: int = 2048


type AllowedRefsFn = Callable[[str, Mapping[str, list[RowData]], Any, Mapping[str, Any] | None], set[str]]


def _named_unit(result: object) -> Any:
    if not isinstance(result, Mapping):
        raise LaceleafError("invalid_result", f"a result must be a dict or unit.result(...), not {type(result).__name__}")
    return result.get("input_unit_ref")


def results_iter(out: Any, fetch_rows: int = FETCH_ROWS) -> Iterator[Any]:
    """Yield every result dict/Result produced by a tool return value or generator."""
    items = out if inspect.isgenerator(out) else (out,)
    for item in items:
        if isinstance(item, Mapping):
            yield item
        elif isinstance(item, (list, tuple)):
            yield from item
        elif isinstance(item, (pa.Table, duckdb.DuckDBPyRelation)):
            batches = (
                item.to_batches(max_chunksize=fetch_rows)
                if isinstance(item, pa.Table)
                else item.to_arrow_reader(fetch_rows)
            )
            for batch in batches:
                yield from batch.to_pylist()
        elif item is None:
            raise LaceleafError("returned_none", "the tool returned or yielded None; return [] when nothing is found")
        else:
            raise LaceleafError("invalid_result", f"a tool must return results, got {type(item).__name__}")


def collect_results(out: Any) -> list[Any]:
    """Everything a tool returned or yielded, as a flat list of results."""
    return list(results_iter(out))


def group_by_unit(batch: Sequence[Unit], results: Sequence[Any]) -> dict[str, list[Any]]:
    """Group a batch tool's results by source unit_ref, refusing any unit outside the batch."""
    refs = {unit.ref for unit in batch}
    found: dict[str, list[Any]] = {}
    for result in results:
        ref = result.unit_ref if type(result) is Result else _named_unit(result)
        if not isinstance(ref, str) or ref not in refs:
            raise LaceleafError(
                "foreign_unit",
                f"a result names unit {ref!r}, which is not in this batch; each "
                f"result must come from unit.result(...) or carry input_unit_ref",
            )
        found.setdefault(ref, []).append(result)
    return found


def _region_target_and_box(ref: str, row: Mapping[str, Any] | None) -> tuple[str, int | None, Box] | None:
    """Resolve `(target_unit_ref, page, region_box)` for a `Region` unit's source row, or None for non-regions."""
    src_reg = parse_region(ref)
    if src_reg is None or src_reg.tag == "t" or not isinstance(row, Mapping):   # a row-defined clip is not a region
        return None
    raw_target = row.get("_target_ref")
    if isinstance(raw_target, str) and raw_target:
        expected_target = raw_target
    elif src_reg.parent_ref.startswith("_files__"):
        expected_target = (
            page_ref(src_reg.parent_ref, src_reg.page)
            if src_reg.page is not None
            else src_reg.parent_ref
        )
    else:
        return None
    t_prefix = expected_target.partition(":")[0]
    parsed_target = parse_file_unit(t_prefix, expected_target) if t_prefix.startswith("_files__") else None
    expected_page = parsed_target.page if parsed_target is not None else None
    if expected_page is None and row.get("page") is not None:
        expected_page = int(row["page"])
    try:
        box = Box(
            float(row["x0"]),
            float(row["y0"]),
            float(row["x1"]),
            float(row["y1"]),
            page=expected_page,
        )
    except (KeyError, TypeError, ValueError, LaceleafError):
        return None
    return expected_target, expected_page, box


def _check_region_cite_bounds(item: Citation, ref: str, unit_row: Mapping[str, Any] | None) -> None:
    """Ensure a citation minted for a `Region`'s target file/page stays strictly inside the region's box."""
    reg_info = _region_target_and_box(ref, unit_row)
    if reg_info is None:
        return
    expected_target, expected_page, region_box = reg_info
    if item.unit_ref != expected_target:
        return
    loc = item.location
    if isinstance(loc, Box):
        if loc.page != expected_page or not box_fully_inside(region_box, loc, eps=STRICT_CONTAINMENT_EPS):
            raise LaceleafError(
                "citation_mismatch",
                f"citation box {loc.rect!r} (page={loc.page!r}) extends outside region box {region_box.rect!r} (page={expected_page!r})",
            )
        return
    if isinstance(loc, TextSpan):
        if expected_page is None:
            raise LaceleafError("citation_mismatch", "image regions do not support text-span citations")
        if not item._path:
            raise LaceleafError("citation_mismatch", f"text-span citation {item.ref!r} cannot be validated against region box")
        _validate_region_text_span(item._path, expected_page, region_box, loc, error_code="citation_mismatch")
        return
    raise LaceleafError(
        "citation_mismatch",
        f"region citations targeting {expected_target!r} must be a Box or TextSpan bounded within the region, not {type(loc).__name__}",
    )


def _check_cite_provenance(
    core: Any,
    item: Citation | str,
    ref: str,
    allowed: set[str],
    *,
    unit_row: Mapping[str, Any] | None = None,
) -> None:
    """Refuse a citation that is not this unit's or its inputs' before it is saved, so it fails this unit alone
    (a batch tool can hand one unit's citation to another). The flush checks the same rule again."""
    from ..citations import ATTACHED_PREFIX, _citation_object_allowed

    if isinstance(item, Citation) and item.ref.startswith(ATTACHED_PREFIX):
        item = item.ref
    if isinstance(item, Citation):
        owner_id = item._bucket_id
        if owner_id is None and item._bucket is not None:
            owner = item._bucket()
            if owner is not None:
                owner_id = getattr(owner, "core", owner).bucket_id
        if owner_id != core.bucket_id:
            raise LaceleafError("citation_mismatch", f"citation {item.ref!r} does not belong to this bucket")
        if not _citation_object_allowed(item, ref, allowed):
            raise LaceleafError("citation_mismatch", f"citation {item.ref!r} does not belong to unit {ref!r} or its inputs")
        if item.ref not in allowed:
            _check_region_cite_bounds(item, ref, unit_row)
        return
    try:
        item.encode("utf-8")
    except UnicodeEncodeError:
        raise LaceleafError("citation_mismatch", "citation reference contains invalid UTF-8") from None
    if item not in allowed:
        raise LaceleafError("citation_mismatch", f"forwarded citation {item!r} not in unit {ref!r}'s allowed provenance")


@dataclass(slots=True)
class ValidatedRecord:
    """One validated tool output record with checked documents and coerced values."""

    values: RowData
    docs: dict[str, tuple[Document, documents.Checked, Citation | None]]
    has_cite: bool
    key_val: str | None


@dataclass(slots=True)
class ValidatedUnit:
    """Validated per-unit output shared by both saved publication and in-memory previews."""

    completed: list[RowData]
    unit_docs: dict[str, list[tuple[RowData, documents.Checked, Citation | None]]]
    unit_allowed: set[str] | None
    records: list[ValidatedRecord]


def result_coercers(columns: Sequence[Sequence[str]]) -> dict[str, Callable[[object], Any]]:
    """Prepare scalar and nested column checks once per run. Citations and documents have dedicated checks."""
    return {name: coerce_for(kind) for name, kind in columns if kind not in ("cite", "doc")}


def _as_record_list(raw: Any) -> list[Mapping[str, Any]]:
    records: Any = [raw] if isinstance(raw, Mapping) else raw
    if not isinstance(records, list) or not all(isinstance(r, Mapping) for r in records):
        raise LaceleafError("invalid_result", "return a row, a list of rows, or []")
    return records


def _no_deepcopy_cols(doc_cols: Sequence[str], coercers: Mapping[str, Callable[[object], Any]]) -> set[str]:
    return set(doc_cols) | {
        name for name, fn in coercers.items() if getattr(fn, "_returns_fresh_copy", False)
    }


def _selection_member_refs(
    sides: Mapping[str, list[RowData]], *, is_selection_target: bool
) -> set[str] | None:
    if not is_selection_target:
        return None
    return {str(m["unit_ref"]) for m in sides.get("_members", ()) if isinstance(m.get("unit_ref"), str)}


def _validate_record_target(
    record: Mapping[str, Any],
    ref: str,
    allowed_cols: set[str],
    member_refs: set[str] | None,
    *,
    is_selection_target: bool,
) -> None:
    unknown = set(record) - allowed_cols
    if unknown:
        raise LaceleafError(
            "invalid_result",
            f"tool returned undeclared columns: {sorted(unknown)}; declared columns: {sorted(allowed_cols)}",
        )
    if is_selection_target and (isinstance(record, Result) or "input_unit_ref" in record):
        named_src = record.unit_ref if isinstance(record, Result) else record["input_unit_ref"]
        if named_src is not None and (
            not isinstance(named_src, str)
            or (named_src != ref and (member_refs is None or named_src not in member_refs))
        ):
            raise LaceleafError(
                "foreign_unit",
                f"input_unit_ref {named_src!r} is not a member of selection {ref!r}",
            )
    elif not is_selection_target and type(record) is Result and record.unit_ref is not None and record.unit_ref != ref:
        raise LaceleafError("invalid_result", f"result targets {record.unit_ref!r}, expected {ref!r}")


def _copy_record_values(record: Mapping[str, Any], no_deepcopy_cols: set[str]) -> RowData:
    return {
        k: (v if (k in no_deepcopy_cols or type(v) in _IMMUTABLE_SCALARS) else deepcopy(v))
        for k, v in record.items()
        if k != "input_unit_ref"
    }


def _coerce_default_key(rec_copy: RowData) -> str | None:
    raw_key = rec_copy.get("key")
    if raw_key is None:
        rec_copy["key"] = None
        return None
    try:
        key_val = coerce_str(str(raw_key))
    except ValueError:
        raise LaceleafError("invalid_result", f"key {raw_key!r} cannot be stored as text") from None
    rec_copy["key"] = key_val
    return key_val


def _validate_doc_column(
    core: Any,
    unit: _Pending,
    d_col: str,
    d_val: Any,
    member_refs: set[str] | None,
    get_allowed: Callable[[], set[str]],
) -> tuple[str, documents.Checked, Citation | None]:
    if not isinstance(d_val, Document):
        raise LaceleafError(
            "invalid_result",
            f"column {d_col!r} holds a document: unit.pages(first, last) or unit.new_document(...), "
            f"not {type(d_val).__name__}",
        )
    ref = unit.ref
    doc_unit = getattr(d_val, "unit", None)
    doc_ref = getattr(doc_unit, "ref", None)
    doc_run = getattr(doc_unit, "_run", None) if doc_unit is not None else None
    doc_bucket = getattr(doc_run, "bucket", None) if doc_run is not None else None
    doc_core = getattr(doc_bucket, "core", None) if doc_bucket is not None else getattr(doc_run, "core", None)
    doc_bucket_id = getattr(doc_core, "bucket_id", None) if doc_core is not None else None
    if doc_bucket_id is not None and doc_bucket_id != core.bucket_id:
        raise LaceleafError(
            "invalid_result",
            f"column {d_col!r}: document does not belong to this bucket",
        )
    if (
        doc_unit is None
        or not isinstance(doc_ref, str)
        or (doc_ref != ref and (member_refs is None or doc_ref not in member_refs))
    ):
        raise LaceleafError(
            "invalid_result",
            f"column {d_col!r}: document does not belong to unit {ref!r}",
        )
    doc_cites: list[Citation] = []
    checked = documents.snapshot(documents.check(doc_unit, d_col, d_val, doc_cites))
    doc_cite = doc_cites[0] if doc_cites else None
    if doc_cite is not None:
        _check_cite_provenance(core, doc_cite, ref, get_allowed(), unit_row=unit.row)
    token = (
        f"pages:{doc_ref}:{d_val.first}-{d_val.last}"
        if d_val.made == "pages" and doc_ref != ref
        else checked.token
    )
    return token, checked, doc_cite


def _validate_record_docs(
    core: Any,
    unit: _Pending,
    rec_copy: RowData,
    doc_cols: Sequence[str],
    member_refs: set[str] | None,
    get_allowed: Callable[[], set[str]],
) -> tuple[
    list[tuple[str, documents.Checked, Citation | None]],
    dict[str, tuple[Document, documents.Checked, Citation | None]],
]:
    row_checked_docs: list[tuple[str, documents.Checked, Citation | None]] = []
    row_doc_map: dict[str, tuple[Document, documents.Checked, Citation | None]] = {}
    for d_col in doc_cols:
        d_val = rec_copy.get(d_col)
        if d_val is None:
            rec_copy[d_col] = None
            continue
        token, checked, doc_cite = _validate_doc_column(core, unit, d_col, d_val, member_refs, get_allowed)
        rec_copy[d_col] = token
        row_checked_docs.append((d_col, checked, doc_cite))
        row_doc_map[d_col] = (d_val, checked, doc_cite)
    return row_checked_docs, row_doc_map


def _reject_undeclared_citations(rec_copy: Mapping[str, Any], cite_col_set: set[str]) -> None:
    for col_name, col_val in rec_copy.items():
        if col_name not in cite_col_set and (
            isinstance(col_val, Citation)
            or (isinstance(col_val, (list, tuple)) and any(isinstance(x, Citation) for x in col_val))
        ):
            raise LaceleafError(
                "invalid_argument",
                f"column {col_name!r} is not declared as a citation column; "
                f"declare {{{col_name!r}: laceleaf.Citation}} in columns= (or return citations in the default 'cite' column)",
            )


def _coerce_record_columns(rec_copy: RowData, coercers: Mapping[str, Callable[[object], Any]]) -> None:
    for col_name, coerce_fn in coercers.items():
        c_raw = rec_copy.get(col_name)
        if c_raw is not None:
            try:
                rec_copy[col_name] = coerce_fn(c_raw)
            except (TypeError, ValueError, OverflowError) as exc:
                expected = getattr(coerce_fn, "_laceleaf_expected_type", None)
                exp_part = f"; expected {expected}" if expected else ""
                detail = f" ({exc})" if str(exc) else ""
                raise LaceleafError(
                    "invalid_result",
                    f"column {col_name!r} cannot hold {c_raw!r} ({type(c_raw).__name__}){exp_part}{detail}",
                ) from None


def _normalize_cite_items(c_col: str, c_val: Any, *, as_list: bool) -> list[Citation | str]:
    if isinstance(c_val, (Citation, str)):
        raw_items: list[Any] = [c_val]
    elif as_list and isinstance(c_val, (list, tuple)):
        # Another layer's `cite` is a list too, so `[row.cite(...), other["cite"]]` is flattened one level.
        raw_items = [x for v in c_val for x in (v if isinstance(v, (list, tuple)) else (v,))]
    else:
        expected = "a Citation, str, or list of citations" if as_list else "a single Citation or str"
        raise LaceleafError(
            "citation_mismatch",
            f"citation in {c_col!r} must be {expected}, not {type(c_val).__name__}",
        )
    for item in raw_items:
        if item is None:
            raise LaceleafError("citation_mismatch", f"citation list in {c_col!r} cannot contain None")
        if not isinstance(item, (Citation, str)):
            raise LaceleafError(
                "citation_mismatch",
                f"citation in {c_col!r} must be a Citation or str, not {type(item).__name__}",
            )
    return raw_items


def _validate_record_cites(
    core: Any,
    unit: _Pending,
    rec_copy: RowData,
    cite_cols: Sequence[str],
    get_allowed: Callable[[], set[str]],
    *,
    effective_default_cite: bool,
) -> None:
    for c_col in cite_cols:
        c_val = rec_copy.get(c_col)
        if c_val is None:
            continue
        # The default `cite` column is always a list; a declared Citation column holds one citation.
        as_list = effective_default_cite and c_col == "cite"
        items = _normalize_cite_items(c_col, c_val, as_list=as_list)
        if items:
            allowed = get_allowed()
            for item in items:
                _check_cite_provenance(core, item, unit.ref, allowed, unit_row=unit.row)
        if as_list:
            rec_copy[c_col] = items or None


def validate_unit_results(
    core: Any,
    unit: _Pending,
    raw: Any,
    *,
    allowed_refs_fn: AllowedRefsFn,
    coercers: Mapping[str, Callable[[object], Any]],
    output_names: set[str],
    cite_cols: Sequence[str],
    doc_cols: Sequence[str],
    effective_default_cite: bool,
    effective_default_key: bool,
    is_selection_target: bool,
) -> ValidatedUnit:
    """Check one unit's result; raises on the first problem, which fails that unit alone."""
    ref, sides = unit.ref, unit.sides
    records = _as_record_list(raw)
    cite_col_set = set(cite_cols)
    no_deepcopy_cols = _no_deepcopy_cols(doc_cols, coercers)

    completed: list[RowData] = []
    validated_records: list[ValidatedRecord] = []
    unit_docs: dict[str, list[tuple[RowData, documents.Checked, Citation | None]]] = {c: [] for c in doc_cols}
    unit_allowed: set[str] | None = None

    def get_allowed() -> set[str]:
        nonlocal unit_allowed
        if unit_allowed is None:
            unit_allowed = allowed_refs_fn(ref, sides, records, unit.row)
        return unit_allowed

    member_refs = _selection_member_refs(sides, is_selection_target=is_selection_target)
    allowed_cols = output_names | {"input_unit_ref"} if is_selection_target else output_names

    for record in records:
        _validate_record_target(record, ref, allowed_cols, member_refs, is_selection_target=is_selection_target)
        if isinstance(record, Result) and hasattr(record, "failure_message"):
            raise LaceleafError("tool_error", record.failure_message)
        rec_copy = _copy_record_values(record, no_deepcopy_cols)
        key_val = _coerce_default_key(rec_copy) if effective_default_key else None
        row_checked_docs, row_doc_map = (
            _validate_record_docs(core, unit, rec_copy, doc_cols, member_refs, get_allowed)
            if doc_cols
            else ([], {})
        )
        _reject_undeclared_citations(rec_copy, cite_col_set)
        _coerce_record_columns(rec_copy, coercers)
        if cite_cols:
            _validate_record_cites(
                core, unit, rec_copy, cite_cols, get_allowed, effective_default_cite=effective_default_cite
            )

        out_row: RowData = {**unit.carried, **rec_copy, "input_unit_ref": ref}
        completed.append(out_row)
        validated_records.append(
            ValidatedRecord(
                values=rec_copy,
                docs=row_doc_map,
                has_cite=("cite" in record),
                key_val=key_val,
            )
        )
        for d_col, checked, doc_cite in row_checked_docs:
            unit_docs[d_col].append((out_row, checked, doc_cite))

    return ValidatedUnit(
        completed=completed,
        unit_docs=unit_docs,
        unit_allowed=unit_allowed,
        records=validated_records,
    )


_MADE_DOCS_SCHEMA: tuple[tuple[str, str], ...] = (
    ("file", "VARCHAR"),
    ("page_count", "BIGINT"),
    ("duration", "DOUBLE"),
    ("sha256", "VARCHAR"),
    ("bytes", "BIGINT"),
    ("blob", "VARCHAR"),
    ("parent", "VARCHAR"),
    ("first_page", "BIGINT"),
    ("cite", "VARCHAR"),
    ("kind", "VARCHAR"),
    ("mime", "VARCHAR"),
    ("error", "VARCHAR"),
)

_MADE_DOCS_PART_COLS: tuple[tuple[str, str], ...] = (
    ("unit_ref", "VARCHAR"),
    *_MADE_DOCS_SCHEMA,
    (_ROW_HASH, "VARCHAR"),
    (_ROW_SEQ, "BIGINT"),
    (_ROW_DELETED, "BOOLEAN"),
)

_DOC_KIND_BY_SUFFIX: dict[str, str] = {
    ".pdf": "pdf",
    ".png": "image",
    ".jpg": "image",
    ".jpeg": "image",
    ".webp": "image",
    ".tif": "image",
    ".tiff": "image",
    ".gif": "image",
    ".bmp": "image",
    ".txt": "text",
    ".md": "text",
    ".csv": "text",
    ".tsv": "text",
    ".json": "text",
    ".html": "text",
    ".htm": "text",
    ".xml": "text",
    ".mp3": "audio",
    ".wav": "audio",
    ".m4a": "audio",
    ".flac": "audio",
    ".ogg": "audio",
    ".aac": "audio",
    ".mp4": "video",
    ".mov": "video",
    ".mkv": "video",
    ".webm": "video",
    ".avi": "video",
}


class _CoreBlobStore:
    """Minimal store adapter for `documents.write` / `documents._media_duration` over `Core.root`."""

    __slots__ = ("root",)

    def __init__(self, core: Core) -> None:
        self.root = core.root

    def stage_path(self) -> Path:
        stage = self.root / "stage"
        stage.mkdir(parents=True, exist_ok=True)
        return stage / uuid.uuid4().hex

    def durable(self, path: Path) -> None:
        with path.open("rb") as fh:
            os.fsync(fh.fileno())


class _BlobRunAdapter:
    __slots__ = ("store",)

    def __init__(self, core: Core) -> None:
        self.store = _CoreBlobStore(core)


def _made_pub_name(into: str, col: str) -> str:
    return f"{into}.{col}"


def _made_backing_name(into: str, col: str) -> str:
    return f"_files__{into}.{col}"


def _check_made_ownership(relations: Mapping[str, RelationDescriptor], into: str, doc_cols: Sequence[str]) -> None:
    """Refuse occupied `<into>.<col>` or `_files__<into>.<col>` names unless owned by `into`."""
    for col in doc_cols:
        pub = _made_pub_name(into, col)
        backing = _made_backing_name(into, col)
        pub_low, back_low = pub.lower(), backing.lower()
        for rel_name, desc in relations.items():
            low = rel_name.lower()
            if low == pub_low:
                if rel_name != pub or desc.policy != "view" or desc.meta.get("made_for") != into:
                    raise LaceleafError(
                        "name_collision",
                        f"cannot publish {into!r}: document collection name {rel_name!r} is already used",
                    )
            elif low == back_low and (
                rel_name != backing or desc.policy != "files" or desc.meta.get("made_for") != into
            ):
                raise LaceleafError(
                    "name_collision",
                    f"cannot publish {into!r}: internal document storage name {rel_name!r} is already used",
                )


def _made_docs_arrow_table(rows: Sequence[Mapping[str, Any]]) -> pa.Table:
    arrays: dict[str, pa.Array] = {}
    for col, dtype_name in _MADE_DOCS_PART_COLS:
        arrays[col] = pa.array([row.get(col) for row in rows], type=duck_to_arrow(dtype_name))
    return pa.table(arrays)


def _write_made_docs_tx(
    core: Core,
    tx: Transaction,
    into: str,
    col: str,
    doc_items: Sequence[tuple[RowData, documents.Checked, Citation | None]],
    allowed_by_unit: Mapping[str, set[str]],
    blob_runner: _BlobRunAdapter,
) -> tuple[str, RelationDescriptor, str]:
    """Write made documents for `(into, col)` into `_files__<into>.<col>`, patching `row[col]` in place."""
    from ..citations import prepare_and_register_citations

    pub_name = _made_pub_name(into, col)
    backing = _made_backing_name(into, col)
    existing_backing = tx.relations.get(backing)
    parts: tuple[str, ...] = () if existing_backing is None else existing_backing.parts

    if doc_items:
        (core.root / "blobs").mkdir(parents=True, exist_ok=True)
        part_seq = next(iter(tx.allocate_ids(f"part_seq:{backing}", 1)))
        id_range = tx.allocate_ids(f"row:{backing}", len(doc_items))
        staged_rows: list[dict[str, Any]] = []
        for uid, (rec, checked, doc_cite) in zip(id_range, doc_items, strict=True):
            sha, size, blob = documents.write(blob_runner, checked)
            doc_ref = f"{backing}:{uid}.0"
            rec[col] = doc_ref
            suffix = Path(checked.name).suffix.lower()
            staged_rows.append(
                {
                    "unit_ref": doc_ref,
                    "file": f"{uid}/{checked.name}",
                    "page_count": checked.page_count,
                    "duration": checked.duration,
                    "sha256": sha,
                    "bytes": size,
                    "blob": blob,
                    "parent": checked.parent,
                    "first_page": checked.first,
                    "cite": doc_cite if doc_cite is not None else checked.cite,
                    "kind": _DOC_KIND_BY_SUFFIX.get(suffix, "other"),
                    "mime": mimetypes.guess_type(checked.name)[0],
                    "error": None,
                    "input_unit_ref": rec.get("input_unit_ref"),
                    _ROW_HASH: "",
                    _ROW_SEQ: part_seq,
                    _ROW_DELETED: False,
                }
            )
        norm_rows, _ = prepare_and_register_citations(
            core,
            tx,
            staged_rows,
            relation_name=backing,
            cite_columns=("cite",),
            existing=existing_backing,
            allowed_forwarded_refs=allowed_by_unit,
        )
        promoted = core._stage_and_promote(backing, _made_docs_arrow_table(norm_rows))
        parts = core._append_run_part(backing, parts, promoted)

    backing_meta: dict[str, JsonValue] = {
        "internal": True,
        "made_for": into,
        "made_col": col,
        "public_name": pub_name,
    }
    backing_desc = RelationDescriptor(
        name=backing,
        schema=_MADE_DOCS_SCHEMA,
        policy="files",
        parts=parts,
        keys=("file",),
        cite_columns=("cite",),
        meta=backing_meta,
    )
    if existing_backing is None or doc_items or existing_backing.meta != backing_meta:
        tx.set_relation(backing_desc)

    cols_sql = ", ".join(["unit_ref", *(c for c, _ in _MADE_DOCS_SCHEMA)])
    pub_sql = (
        f"SELECT {cols_sql} FROM {duckdb_ref(backing, backing_desc)} "
        f"WHERE unit_ref IN (SELECT {q(col)} FROM {duckdb_ref(into)} WHERE {q(col)} IS NOT NULL)"
    )
    return pub_name, backing_desc, pub_sql
