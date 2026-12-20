"""Splitters: the pages, clips and frame samples of file collections, the chunk windows of stored text, and the
plugin sub-units of files. Each is a lazy SELECT over the public relations of one pinned revision, so its rows
keep the files view's unit_refs and columns and cite through the files view; nothing is stored until a tool runs over it."""
from __future__ import annotations

import json
import math
import mimetypes
import numbers
import re
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import duckdb
import duckdb.func
import pyarrow as pa

from ..core.engine import _validate_single_select, duckdb_ref, public_kind
from ..core.spec import tool
from ..errors import LaceleafError
from ..media.blobs import IMAGE_SUFFIXES
from ..media.blobs import ensure as ensure_blob
from ..media.byte_facts import file_text
from ..schema import FILES, NAME, digest, empty_select, lit, q
from ..storage.catalog import RelationDescriptor
from ..storage.handles import _declare, _meta, _relation, _relation_bucket, _RevisionHandle
from ..storage.refs import (
    ENTITY_SQL,
    FIELD_RE,
    MAX_STEP_US,
    page_ref,
    parse_file_unit,
    plugin_unit_ref,
    region_unit_ref,
)
from ..units import Box, Chunk, Citation, plugins

if TYPE_CHECKING:
    from ..bucket import Bucket
    from ..relation import Relation


# ---- one pinned revision ---------------------------------------------------------------------------------

@dataclass
class _Pinned:
    """A cursor on one revision, and that revision's relations when they are known. A Relation read before the
    bucket last changed is split at its own revision, whose file collections are read from the cursor's catalog."""

    bucket: Bucket
    cur: duckdb.DuckDBPyConnection
    handle: _RevisionHandle
    relations: Mapping[str, RelationDescriptor] | None

    def kind(self, name: str) -> str | None:
        desc = (self.relations or {}).get(name)
        return None if desc is None else public_kind(desc)

    def is_collection(self, name: str) -> bool:
        if self.relations is not None:
            return self.kind(name) == "collection"
        views = {n for n, in self.cur.execute("SELECT view_name FROM duckdb_views() WHERE schema_name = 'main'").fetchall()}
        return name in views and f"_files__{name}" in views

    def relation(self, rel: duckdb.DuckDBPyRelation) -> Relation:
        return _relation(rel, self.bucket, rev_handle=self.handle)


def _pin(bucket: Bucket, target: object = None) -> _Pinned:
    """The bucket's current revision, or the revision a Relation `target` of this bucket was read at."""
    from ..relation import Relation

    handle = _meta(target).rev_handle if isinstance(target, Relation) else None
    if handle is not None:
        if handle.con is None:
            raise LaceleafError("closed", "this Relation's bucket is no longer available")
        cur = handle.con.cursor()
        cur.execute("SET search_path = 'main'")
        with bucket.core._read_rev() as rev:
            relations = dict(rev.relations) if rev.revision == handle.revision else None
        return _Pinned(bucket, cur, handle, relations)
    for _ in range(3):   # the descriptors must be those of the revision the cursor reads
        with bucket.core._read_rev() as rev:
            revision, relations = rev.revision, dict(rev.relations)
        cur, handle = bucket._cursor_with_handle()
        if handle.revision == revision:
            return _Pinned(bucket, cur, handle, relations)
    raise LaceleafError("conflict", "the bucket kept changing while a selection was read; try again")


def _relation_name(text: str) -> str | None:
    """`text` as a relation name (a project's `<project>.<name>` included), or None for anything else."""
    name = text.strip()
    return name if all(NAME.match(part) for part in name.split(".")) else None


# ---- SQL of the units a file row splits into ---------------------------------------------------------------

def _pages_sql(source: str) -> str:
    return (
        f"SELECT {ENTITY_SQL.format('unit_ref')} || 'p' || page || '.' || split_part(unit_ref, '.', -1) AS unit_ref, "
        f"file, page, page_count FROM (SELECT *, unnest(range(1, page_count + 1)) AS page FROM {source} "
        "WHERE page_count IS NOT NULL AND page_count > 0)"
    )


def _image_files_sql(source: str) -> str:
    img_ext = "lower(regexp_extract(split_part(file, '/', -1), '(?s)^.+(\\.[^.]+)$', 1))"
    return (
        f"SELECT unit_ref FROM {source} "
        "WHERE (page_count IS NULL OR page_count <= 0) "
        f"AND (kind = 'image' OR {img_ext} IN ({_IMAGE_SUFFIX_LIST_SQL}))"
    )


def _clips_sql(source: str, step_us: int) -> str:
    """Consecutive `[t0, t1)` windows of whole microseconds; the last one ends at the file's duration."""
    step = f"{int(step_us)}::BIGINT"
    return (
        f"SELECT {ENTITY_SQL.format('unit_ref')} || 'c' || idx || 'u' || {lit(str(int(step_us)))} || '.' "
        "|| split_part(unit_ref, '.', -1) AS unit_ref, file, CAST(t0_us AS DOUBLE) / 1000000.0 AS t0, "
        "CAST(t1_us AS DOUBLE) / 1000000.0 AS t1, CAST(t1_us - t0_us AS DOUBLE) / 1000000.0 AS duration "
        f"FROM (SELECT unit_ref, file, idx, idx * {step} AS t0_us, CASE WHEN idx = n - 1 THEN dur_us ELSE (idx + 1) * {step} "
        f"END AS t1_us FROM (SELECT *, unnest(range(0, n)) AS idx FROM (SELECT unit_ref, file, dur_us, "
        f"1 + (dur_us - 1) // {step} AS n FROM (SELECT unit_ref, file, CAST(round(duration * 1000000.0) AS BIGINT) "
        f"AS dur_us FROM {source} WHERE duration IS NOT NULL AND duration > 0) WHERE dur_us >= 1)))"
    )


def _chunks_sql(rows: str, chars: int, overlap: int) -> str:
    """Windows of `chars` code points of `rows` (`unit_ref`, `chunk_field`, `text`) starting every
    `chars - overlap`, without a last window the one before already reaches the end of."""
    size, step = int(chars), int(chars) - int(overlap)
    return (
        f"SELECT {ENTITY_SQL.format('unit_ref')} || '~' || chunk_field || ':' || char_start || '-' || char_end "
        "|| '.' || split_part(unit_ref, '.', -1) AS unit_ref, unit_ref AS parent_ref, chunk_field, char_start, "
        "char_end, substring(text, char_start + 1, char_end - char_start) AS text "
        f"FROM (SELECT unit_ref, chunk_field, text, n, char_start, least(char_start + {size}, n) AS char_end "
        "FROM (SELECT unit_ref::VARCHAR AS unit_ref, chunk_field::VARCHAR AS chunk_field, text::VARCHAR AS text, "
        f"length(text) AS n, unnest(range(0, length(text), {step})) AS char_start "
        f"FROM {rows} WHERE text IS NOT NULL) WHERE char_start = 0 OR char_start + {int(overlap)} < n)"
    )


def _read_text(path: str) -> str | None:
    try:
        return file_text(path)
    except (OSError, UnicodeDecodeError):
        return None
    except LaceleafError as err:
        if err.code == "gone":
            return None   # a `copy=False` original that moved or changed: no text, like a missing file
        raise


# ---- selections ------------------------------------------------------------------------------------------

def check_owner(bucket: Bucket, target: object) -> None:
    """Refuse a Relation that belongs to another (or no) bucket before anything resolves its name."""
    from ..relation import Relation

    if isinstance(target, duckdb.DuckDBPyRelation):
        if not isinstance(target, Relation) or _relation_bucket(target) is not bucket:
            raise LaceleafError("invalid_argument", "this Relation belongs to another bucket (or none); "
                             "pass a relation name, a saved view, a SELECT, or a Relation of this bucket")
    elif not isinstance(target, str):
        raise LaceleafError("invalid_argument", "pass a relation name, a saved view, a SELECT, or a Relation of this bucket")


def _whole(target: str | Relation) -> str | None:
    return target if isinstance(target, str) else _meta(target).collection


def _target_sql(pin: _Pinned, target: str) -> str | None:
    """Validate a SQL string `target` as a single SELECT, or return None if `target` is a known relation name.

    Unknown bare relation names raise `unknown_name`; invalid or non-SELECT SQL raises `invalid_sql`.
    """
    if pin.kind(target) is not None:
        return None
    if _relation_name(target) is not None:
        raise LaceleafError("unknown_name", f"there is no relation named {target!r} in this bucket")
    return _validate_single_select(pin.cur, target)


def selection_sql(pin: _Pinned, target: str | Relation) -> str:
    """SQL for the `unit_ref`s a relation name, saved view, SELECT, or Relation of this bucket selects. A
    Relation gives the refs it holds, read in its own project schema at its own revision."""
    if isinstance(target, str):
        sql = _target_sql(pin, target)
        if sql is None:
            return f"SELECT unit_ref FROM {duckdb_ref(target, pin.relations.get(target) if pin.relations else None)}"
        return f"SELECT unit_ref FROM ({sql}\n)"
    if "unit_ref" not in target.columns:
        raise LaceleafError("no_unit_ref", "the selection has no unit_ref column")
    pin.cur.register("_laceleaf_selection", target.project("unit_ref").to_arrow_table())
    return "SELECT unit_ref FROM _laceleaf_selection"


def file_units_sql(pin: _Pinned, target: str | Relation, build: Callable[[str], str], *, parents: bool = False) -> str:
    """SQL for the units `build(source)` makes from a FROM-clause source of file rows, kept to the files (or
    pages and clips) `target` selects, and with `parents` the files its pages and clips are of. An empty
    selection builds over typed empty file rows."""
    whole = _whole(target)
    if whole is not None and pin.is_collection(whole):
        return build(duckdb_ref(whole, pin.relations.get(whole) if pin.relations else None))
    chosen = selection_sql(pin, target)
    homes = pin.cur.execute(
        f"SELECT DISTINCT split_part(unit_ref, ':', 1) FROM ({chosen}) WHERE unit_ref IS NOT NULL ORDER BY 1"
    ).fetchall()
    collections: list[str] = []
    for (home,) in homes:
        name = str(home).removeprefix("_files__")
        if not pin.is_collection(name):
            raise LaceleafError("invalid_argument", f"the selection holds units of {home!r}, not of a file collection")
        if name not in collections:
            collections.append(name)
    if not collections:
        return build(f"({empty_select(FILES)})")
    of_parent = f" OR s.unit_ref IN (SELECT file_ref(unit_ref) FROM ({chosen}))" if parents else ""
    return " UNION ALL BY NAME ".join(
        f"SELECT * FROM ({build(duckdb_ref(c, pin.relations.get(c) if pin.relations else None))}) s "
        f"WHERE s.unit_ref IN ({chosen}) OR file_ref(s.unit_ref) IN ({chosen})"
        f"{of_parent}" for c in collections
    )


def pages(bucket: Bucket, target: str | Relation) -> Relation:
    """The PDF pages of a file collection, a saved view, a SELECT, or a filtered Relation of files or pages."""
    check_owner(bucket, target)
    pin = _pin(bucket, target)
    sql = file_units_sql(pin, target, _pages_sql)
    return _declare(pin.relation(pin.cur.sql(sql)), target, {"split": "pages"})


def image_files(bucket: Bucket, target: str | Relation) -> Relation:
    """The standalone image file refs (`unit_ref`) of a file collection, view, SELECT, or filtered/projected Relation."""
    check_owner(bucket, target)
    pin = _pin(bucket, target)
    sql = file_units_sql(pin, target, _image_files_sql)
    return _declare(pin.relation(pin.cur.sql(sql)), target, {"split": "image_files"})


def clips(bucket: Bucket, target: str | Relation, *, seconds: float | None, files: str | None = None) -> Relation:
    """`seconds`-long `[t0, t1)` windows of the audio and video in a collection, view, SELECT or Relation; or,
    with no `seconds`, one clip per row of a table, layer, view, SELECT or Relation with `t0, t1` columns."""
    check_owner(bucket, target)
    pin = _pin(bucket, target)
    if _has_time_rows(pin, target):
        if seconds is not None:
            raise LaceleafError("invalid_argument", "pass seconds= over files, or a source with t0, t1 columns, not both")
        return _row_clips(pin, target, files)
    if seconds is None and not _holds_file_units(pin, target):
        raise LaceleafError("invalid_argument", "clips() needs seconds= over files, or a source with t0, t1 columns")
    step_us = _micros(seconds, "seconds")
    sql = file_units_sql(pin, target, lambda src: _clips_sql(src, step_us))
    return _declare(pin.relation(pin.cur.sql(sql)), target, {"split": "clips", "seconds": step_us / 1_000_000})


def _source_rel(pin: _Pinned, target: str | Relation) -> duckdb.DuckDBPyRelation | None:
    """The rows `target` names, or None for a whole file collection."""
    whole = _whole(target)
    if whole is not None and pin.is_collection(whole):
        return None
    if not isinstance(target, str):
        return target
    sql = _target_sql(pin, target)
    return pin.cur.sql(sql if sql is not None else
                       f"SELECT * FROM {duckdb_ref(target, pin.relations.get(target) if pin.relations else None)}")


def _holds_file_units(pin: _Pinned, target: str | Relation) -> bool:
    rel = _source_rel(pin, target)
    if rel is None:
        return True
    if "unit_ref" not in rel.columns:
        return False
    return bool(rel.aggregate("bool_or(starts_with(unit_ref, '_files__'))").fetchall()[0][0])


def _has_time_rows(pin: _Pinned, target: str | Relation) -> bool:
    """Whether `target` is rows with `t0, t1` columns that are not themselves clips of files."""
    rel = _source_rel(pin, target)
    return rel is not None and {"t0", "t1"} <= set(rel.columns) and not _holds_file_units(pin, target)


def _row_time(idx: int, r: dict[str, Any], col: str) -> float:
    raw = r.get(col)
    if raw is None:
        raise LaceleafError("invalid_argument", f"row {idx} has no {col}")
    if isinstance(raw, bool) or not isinstance(raw, numbers.Real) or not math.isfinite(float(raw)):
        raise LaceleafError("invalid_argument", f"row {idx} {col} must be a finite number of seconds, not {raw!r}")
    return float(raw)


def _row_clips(pin: _Pinned, target: str | Relation, files: str | None) -> Relation:
    """One clip per row, `[t0, t1)` of the file the row names as regions() finds it, keeping the row's columns."""
    src_table = _read_region_source(pin, target)
    cols = list(src_table.column_names)
    if "unit_ref" not in cols:
        raise LaceleafError("no_unit_ref", "the selection has no unit_ref column")
    rows = src_table.to_pylist()
    collections = _pin_collections(pin, files)
    by_file_ref, by_file_name = _index_region_files(pin, collections) if rows else ({}, {})
    durations: dict[str, float | None] = {}
    for coll in collections if rows else ():
        cref_sql = duckdb_ref(coll, pin.relations.get(coll) if pin.relations else None)
        durations.update((str(u), d) for u, d in pin.cur.execute(f"SELECT unit_ref, duration FROM {cref_sql}").fetchall())
    reserved = {"unit_ref", "file", "t0", "t1", "duration", "_target_ref"}
    extra_cols = [c for c in cols if c not in reserved]
    out_records: list[dict[str, Any]] = []
    for idx, r in enumerate(rows):
        src_uref = r.get("unit_ref")
        if not isinstance(src_uref, str) or not src_uref:
            raise LaceleafError("invalid_argument", f"row {idx} has missing or non-string unit_ref")
        t0, t1 = _row_time(idx, r, "t0"), _row_time(idx, r, "t1")
        if t0 < 0 or t1 <= t0:
            raise LaceleafError("invalid_argument", f"row {idx} time range ({t0!r}, {t1!r}) must satisfy 0 <= t0 < t1")
        file_ref, file_name = _resolve_file_from_row(idx, {**r, "page": None}, by_file_ref, by_file_name)[:2]
        dur = durations.get(file_ref)
        if dur is None or dur <= 0:
            raise LaceleafError("invalid_argument", f"row {idx} file {file_name!r} is not audio or video")
        if t0 >= dur:
            raise LaceleafError("invalid_argument", f"row {idx} t0={t0!r} is past the end of {file_name!r} ({dur} s)")
        t1 = min(t1, float(dur))
        out_records.append({
            "unit_ref": region_unit_ref(src_uref, tag="t"),
            **{c: r.get(c) for c in extra_cols},
            "file": file_name, "t0": t0, "t1": t1, "duration": t1 - t0, "_target_ref": file_ref,
        })
    out_schema = pa.schema([
        pa.field("unit_ref", pa.string()),
        *(src_table.schema.field(c) for c in extra_cols),
        pa.field("file", pa.string()),
        pa.field("t0", pa.float64()),
        pa.field("t1", pa.float64()),
        pa.field("duration", pa.float64()),
        pa.field("_target_ref", pa.string()),
    ])
    table = pa.Table.from_pylist(out_records, schema=out_schema)
    return _declare(pin.relation(pin.cur.from_arrow(table)), target, {"split": "clips", "seconds": None, "files": files})


def frames(bucket: Bucket, target: str | Relation, *, every: float | None, fps: float | None) -> Relation:
    """Sample times `every=` seconds (or `fps=` a second) through the videos a collection, view, SELECT or
    Relation selects: sample k is the clip unit `[k * every, (k + 1) * every)` of its file, and nothing is
    decoded until a tool runs over it. `laceleaf_tools.video_frames` over a sample gives the frame on screen at its `t0`,
    citing that frame's display interval. plan() counts the samples asked for, not distinct frames."""
    check_owner(bucket, target)
    step_us = frame_step(every, fps)
    pin = _pin(bucket, target)
    files = file_units_sql(pin, target, lambda src: f"SELECT * FROM {src}", parents=True)
    other = pin.cur.execute(
        f"SELECT file, coalesce(kind, 'unknown') FROM ({files}) WHERE kind IS DISTINCT FROM 'video' LIMIT 1"
    ).fetchall()
    if other:
        raise LaceleafError("invalid_argument", f"frames() needs video files; {other[0][0]!r} is {other[0][1]}")
    sql = file_units_sql(pin, target, lambda src: _clips_sql(src, step_us))
    return _declare(pin.relation(pin.cur.sql(sql)), target, {"split": "frames", "seconds": step_us / 1_000_000})


def units(bucket: Bucket, target: str | Relation, kind: str) -> Relation:
    """Enumerate addressable sub-units of the files a collection, view, SELECT or Relation selects, with a
    registered unit adapter. A file matches the adapter by its name's, its blob's or its MIME type's extension."""
    check_owner(bucket, target)
    adapter = plugins.get_unit_adapter(kind)
    if adapter is None:
        raise LaceleafError("invalid_argument", f"no unit adapter is registered for kind {kind!r}")
    pin = _pin(bucket, target)
    files = file_units_sql(pin, target, lambda src: f"SELECT * FROM {src}")
    rows = pin.cur.execute(f"SELECT unit_ref, file, blob, mime FROM ({files})").fetchall()
    blobs = bucket.core.root / "blobs"
    records: list[dict[str, Any]] = []
    extra: list[str] = []
    reserved = {"unit_ref", "file", "unit_id", "data_json"}
    for file_ref, file_name, blob, mime in rows:
        suffixes = {Path(str(file_name)).suffix.lower(), Path(str(blob)).suffix.lower()}
        suffixes.update(mimetypes.guess_all_extensions(str(mime), strict=False) if mime else ())
        if not suffixes & adapter.suffixes:
            continue
        blob_path = Path(ensure_blob(str(blobs / str(blob))))
        for uid, attrs in plugins.enumerate_unique_units(adapter, blob_path).items():
            rec: dict[str, Any] = {"unit_ref": plugin_unit_ref(str(file_ref), kind, uid), "file": str(file_name),
                                   "unit_id": uid, "data_json": plugins.canonical_json(attrs, "unit data")}
            for k, v in attrs.items():
                if k not in reserved and (isinstance(v, (str, int, float, bool)) or v is None):
                    rec[k] = v
                    if k not in extra:
                        extra.append(k)
            records.append(rec)
    cols = ["unit_ref", "file", "unit_id", *extra, "data_json"]
    if records:
        table = pa.Table.from_pylist([{c: r.get(c) for c in cols} for r in records])
    else:
        table = pa.table({c: pa.array([], pa.string()) for c in cols})
    return pin.relation(pin.cur.from_arrow(table))


# ---- regions ---------------------------------------------------------------------------------------------

def _parse_region_box(raw: Any, label: str = "box") -> tuple[float, float, float, float]:
    """Validate and normalize a `(x0, y0, x1, y1)` box in `[0, 1]` with `x0 < x1` and `y0 < y1`."""
    if isinstance(raw, Box):
        return raw.rect
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise LaceleafError("invalid_argument", f"{label} is not valid JSON box geometry: {exc}") from None
        raw = parsed
    if isinstance(raw, Mapping):
        if not all(k in raw for k in ("x0", "y0", "x1", "y1")):
            raise LaceleafError("invalid_argument", f"{label} mapping must contain x0, y0, x1, y1")
        vals = [raw["x0"], raw["y0"], raw["x1"], raw["y1"]]
    elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes, bytearray)) and len(raw) == 4:
        vals = list(raw)
    else:
        raise LaceleafError("invalid_argument", f"{label} must be a Box or 4-element (x0, y0, x1, y1) sequence, not {raw!r}")
    coords: list[float] = []
    for v in vals:
        if isinstance(v, bool) or not isinstance(v, numbers.Real):
            raise LaceleafError("invalid_argument", f"{label} coordinates must be finite real numbers in [0, 1], not {raw!r}")
        num = float(v)
        if not math.isfinite(num):
            raise LaceleafError("invalid_argument", f"{label} coordinates must be finite real numbers in [0, 1], not {raw!r}")
        coords.append(0.0 if num == 0.0 else num)
    x0, y0, x1, y1 = coords
    if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
        raise LaceleafError("invalid_argument", f"{label} {(x0, y0, x1, y1)!r} must satisfy 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1")
    return (x0, y0, x1, y1)


_IMAGE_SUFFIX_LIST_SQL = ", ".join(lit(s) for s in sorted(IMAGE_SUFFIXES))


def _regions_template_sql(source: str, rect: tuple[float, float, float, float], box_hash: str) -> str:
    x0, y0, x1, y1 = rect
    ent = ENTITY_SQL.format("unit_ref")
    ver = "split_part(unit_ref, '.', -1)"
    img_ext = "lower(regexp_extract(split_part(file, '/', -1), '(?s)^.+(\\.[^.]+)$', 1))"
    pdf_part = (
        f"SELECT {ent} || '^p' || page || '_' || {lit(box_hash)} || '.' || {ver} AS unit_ref, "
        f"file, CAST(page AS BIGINT) AS page, "
        f"CAST({x0!r} AS DOUBLE) AS x0, CAST({y0!r} AS DOUBLE) AS y0, "
        f"CAST({x1!r} AS DOUBLE) AS x1, CAST({y1!r} AS DOUBLE) AS y1, "
        f"{ent} || 'p' || page || '.' || {ver} AS _target_ref "
        f"FROM (SELECT *, unnest(range(1, page_count + 1)) AS page FROM {source} "
        "WHERE page_count IS NOT NULL AND page_count > 0)"
    )
    img_part = (
        f"SELECT {ent} || '^i_' || {lit(box_hash)} || '.' || {ver} AS unit_ref, "
        f"file, CAST(NULL AS BIGINT) AS page, "
        f"CAST({x0!r} AS DOUBLE) AS x0, CAST({y0!r} AS DOUBLE) AS y0, "
        f"CAST({x1!r} AS DOUBLE) AS x1, CAST({y1!r} AS DOUBLE) AS y1, "
        f"unit_ref AS _target_ref "
        f"FROM {source} "
        f"WHERE (page_count IS NULL OR page_count <= 0) "
        f"AND (kind = 'image' OR {img_ext} IN ({_IMAGE_SUFFIX_LIST_SQL}))"
    )
    return f"({pdf_part}) UNION ALL ({img_part})"


def _template_regions_sql(
    pin: _Pinned,
    target: str | Relation,
    rect: tuple[float, float, float, float],
    box_hash: str,
) -> str:
    whole = _whole(target)
    if whole is not None and pin.is_collection(whole):
        return _regions_template_sql(duckdb_ref(whole, pin.relations.get(whole) if pin.relations else None), rect, box_hash)
    chosen = selection_sql(pin, target)
    homes = pin.cur.execute(
        f"SELECT DISTINCT split_part(unit_ref, ':', 1) FROM ({chosen}) WHERE unit_ref IS NOT NULL ORDER BY 1"
    ).fetchall()
    collections: list[str] = []
    for (home,) in homes:
        name = str(home).removeprefix("_files__")
        if not pin.is_collection(name):
            raise LaceleafError("invalid_argument", f"the selection holds units of {home!r}, not of a file collection")
        if name not in collections:
            collections.append(name)
    if not collections:
        return _regions_template_sql(f"({empty_select(FILES)})", rect, box_hash)
    return " UNION ALL BY NAME ".join(
        f"SELECT * FROM ({_regions_template_sql(duckdb_ref(c, pin.relations.get(c) if pin.relations else None), rect, box_hash)}) s "
        f"WHERE s._target_ref IN ({chosen}) OR file_ref(s._target_ref) IN ({chosen})"
        for c in collections
    )


def _pin_collections(pin: _Pinned, files: str | None) -> list[str]:
    if files is not None:
        if not isinstance(files, str) or not pin.is_collection(files):
            raise LaceleafError("invalid_argument", f"files={files!r} is not a file collection in this bucket")
        return [files]
    if pin.relations is not None:
        return sorted(
            name for name, desc in pin.relations.items()
            if public_kind(desc) == "collection"
        )
    views = {n for n, in pin.cur.execute("SELECT view_name FROM duckdb_views() WHERE schema_name = 'main'").fetchall()}
    return sorted(n for n in views if f"_files__{n}" in views)


def _extract_cite_ref(val: Any) -> str | None:
    if isinstance(val, Citation):
        return val.ref
    if isinstance(val, str):
        return val
    if isinstance(val, list) and len(val) == 1:
        item = val[0]
        if isinstance(item, Citation):
            return item.ref
        if isinstance(item, str):
            return item
    return None


def _is_box_cite_column(pin: _Pinned, target: str | Relation, col: str, rows: list[dict[str, Any]]) -> bool:
    if isinstance(target, str) and pin.relations is not None and target in pin.relations:
        if col in pin.relations[target].cite_columns:
            return True
    elif not isinstance(target, str) and pin.relations is not None:
        coll = _meta(target).collection
        if coll is not None and coll in pin.relations and col in pin.relations[coll].cite_columns:
            return True
    if col == "cite":
        return True
    for r in rows:
        val = r.get(col)
        if val is None:
            continue
        cref = _extract_cite_ref(val)
        return cref is not None and "#b:" in cref
    return False


def _read_region_source(pin: _Pinned, target: str | Relation) -> pa.Table:
    if isinstance(target, str):
        sql = _target_sql(pin, target)
        if sql is None:
            sql = f"SELECT * FROM {duckdb_ref(target, pin.relations.get(target) if pin.relations else None)}"
        return pin.cur.sql(sql).to_arrow_table()
    return target.to_arrow_table()


def _detect_box_mode(
    pin: _Pinned,
    target: str | Relation,
    cols: list[str],
    rows: list[dict[str, Any]],
    box_col: str | None,
) -> tuple[str, str | None]:
    col_set = set(cols)
    if box_col is not None:
        if box_col not in col_set:
            raise LaceleafError("invalid_argument", f"box column {box_col!r} not found in source (available: {cols})")
        return ("cite" if _is_box_cite_column(pin, target, box_col, rows) else "box_col"), box_col
    if {"x0", "y0", "x1", "y1"} <= col_set:
        return "xy", None
    for cand in ("box", "bbox"):
        if cand in col_set:
            return "box_col", cand
    # Fall back to a declared citation column or `cite`.
    cite_candidates: list[str] = []
    rel_name = target if isinstance(target, str) else _meta(target).collection
    if rel_name is not None and pin.relations is not None and rel_name in pin.relations:
        cite_candidates.extend(c for c in pin.relations[rel_name].cite_columns if c in col_set)
    if "cite" in col_set and "cite" not in cite_candidates:
        cite_candidates.append("cite")
    if cite_candidates:
        return "cite", cite_candidates[0]
    raise LaceleafError(
        "invalid_argument",
        "regions() requires box=(x0, y0, x1, y1) or a source with x0/y0/x1/y1, box/bbox, or Box citation column",
    )


def _fetch_region_cites(
    pin: _Pinned,
    rows: list[dict[str, Any]],
    chosen_col: str,
) -> dict[str, tuple[str, str, str, str]]:
    from ..citations.sql import CITATION_REGISTRY_NAME

    needed_cites: list[str] = []
    for idx, r in enumerate(rows):
        cref = _extract_cite_ref(r.get(chosen_col))
        if cref is None:
            raise LaceleafError("invalid_argument", f"row {idx} has missing or multi-element box citation in {chosen_col!r}")
        needed_cites.append(cref)
    uniq_cites = list(dict.fromkeys(needed_cites))
    cite_info: dict[str, tuple[str, str, str, str]] = {}
    for c_ref, t_uref, c_src, c_kind, loc_json in pin.cur.execute(
        f"SELECT cite, target_unit_ref, source, kind, location_json FROM main.{q(CITATION_REGISTRY_NAME)} "
        "WHERE cite IN (SELECT unnest(?::VARCHAR[]))",
        [uniq_cites],
    ).fetchall():
        cite_info[str(c_ref)] = (str(t_uref), str(c_src), str(c_kind), str(loc_json or "{}"))
    return cite_info


def _index_region_files(
    pin: _Pinned,
    collections: list[str],
) -> tuple[
    dict[str, tuple[str, str, str | None, int | None, str | None]],
    dict[str, list[tuple[str, str, str | None, int | None, str | None]]],
]:
    by_file_ref: dict[str, tuple[str, str, str | None, int | None, str | None]] = {}
    by_file_name: dict[str, list[tuple[str, str, str | None, int | None, str | None]]] = {}
    for coll in collections:
        cref_sql = duckdb_ref(coll, pin.relations.get(coll) if pin.relations else None)
        for uref, fname, kind, pcount, blob in pin.cur.execute(
            f"SELECT unit_ref, file, kind, page_count, blob FROM {cref_sql}"
        ).fetchall():
            entry = (
                coll,
                str(uref),
                str(kind) if kind is not None else None,
                int(pcount) if pcount is not None else None,
                str(blob) if blob is not None else None,
            )
            by_file_ref[str(uref)] = (str(fname), entry[0], entry[2], entry[3], entry[4])
            by_file_name.setdefault(str(fname), []).append(entry)
    return by_file_ref, by_file_name


def _extract_saved_region_box(
    idx: int,
    r: dict[str, Any],
    mode: str,
    chosen_col: str | None,
    cite_info: dict[str, tuple[str, str, str, str]],
) -> tuple[tuple[float, float, float, float], str | None, int | None]:
    if mode == "xy":
        return _parse_region_box((r.get("x0"), r.get("y0"), r.get("x1"), r.get("y1")), f"row {idx} box"), None, None
    if mode == "box_col":
        assert chosen_col is not None
        return _parse_region_box(r.get(chosen_col), f"row {idx} {chosen_col}"), None, None
    assert chosen_col is not None
    cref = _extract_cite_ref(r.get(chosen_col))
    if cref is None or cref not in cite_info:
        raise LaceleafError("invalid_argument", f"row {idx} citation {cref!r} was not found in the citation registry")
    t_uref, _c_src, c_kind, loc_json = cite_info[cref]
    if c_kind != "box":
        raise LaceleafError("invalid_argument", f"row {idx} citation {cref!r} has kind {c_kind!r}, expected 'box'")
    loc_data = json.loads(loc_json)
    rect = _parse_region_box(loc_data, f"row {idx} citation box")
    raw_cp = loc_data.get("page")
    cit_page = int(raw_cp) if raw_cp is not None else None
    return rect, t_uref, cit_page


def _resolve_file_from_row(
    idx: int,
    r: dict[str, Any],
    by_file_ref: dict[str, tuple[str, str, str | None, int | None, str | None]],
    by_file_name: dict[str, list[tuple[str, str, str | None, int | None, str | None]]],
) -> tuple[str, str, str | None, int | None, str | None, int | None]:
    raw_file = r.get("file")
    in_ref = r.get("input_unit_ref")
    parsed_in = (
        parse_file_unit(in_ref.partition(":")[0], in_ref)
        if isinstance(in_ref, str) and in_ref.startswith("_files__")
        else None
    )
    file_ref_str: str | None = None
    file_name: str | None = None
    file_kind: str | None = None
    page_count: int | None = None
    blob_name: str | None = None
    if parsed_in is not None and parsed_in.file_ref in by_file_ref:
        cand_fname, _coll, cand_kind, cand_pc, cand_blob = by_file_ref[parsed_in.file_ref]
        if raw_file is None or str(raw_file) == cand_fname:
            file_ref_str, file_name, file_kind, page_count, blob_name = (
                parsed_in.file_ref, cand_fname, cand_kind, cand_pc, cand_blob,
            )
    if file_ref_str is None:
        if not isinstance(raw_file, str) or not raw_file:
            raise LaceleafError("invalid_argument", f"row {idx} is missing a valid 'file' value")
        matches = by_file_name.get(raw_file, [])
        if not matches:
            raise LaceleafError("invalid_argument", f"file {raw_file!r} in row {idx} was not found in any file collection")
        if len(matches) > 1:
            colls = ", ".join(repr(m[0]) for m in matches)
            raise LaceleafError(
                "invalid_argument",
                f"file {raw_file!r} in row {idx} exists in multiple collections ({colls}); pass files= to choose one",
            )
        _coll, file_ref_str, file_kind, page_count, blob_name = matches[0]
        file_name = raw_file
    raw_page = r.get("page")
    page_num: int | None = None
    if raw_page is not None:
        if isinstance(raw_page, bool) or not isinstance(raw_page, int):
            raise LaceleafError("invalid_argument", f"row {idx} page must be a 1-based integer or None, not {raw_page!r}")
        page_num = int(raw_page)
    elif parsed_in is not None and parsed_in.page is not None:
        page_num = parsed_in.page
    assert file_name is not None
    return file_ref_str, file_name, file_kind, page_count, blob_name, page_num


def _resolve_saved_region_target(
    idx: int,
    r: dict[str, Any],
    cit_target: str | None,
    cit_page: int | None,
    by_file_ref: dict[str, tuple[str, str, str | None, int | None, str | None]],
    by_file_name: dict[str, list[tuple[str, str, str | None, int | None, str | None]]],
) -> tuple[str, int | None, str]:
    if cit_target is not None:
        parsed_t = parse_file_unit(cit_target.partition(":")[0], cit_target)
        if parsed_t is None or parsed_t.file_ref not in by_file_ref:
            raise LaceleafError("invalid_argument", f"row {idx} box citation target {cit_target!r} is not a live file unit")
        file_ref_str = parsed_t.file_ref
        file_name, _coll, file_kind, page_count, blob_name = by_file_ref[file_ref_str]
        page_num = parsed_t.page if parsed_t.page is not None else cit_page
    else:
        file_ref_str, file_name, file_kind, page_count, blob_name, page_num = _resolve_file_from_row(
            idx, r, by_file_ref, by_file_name,
        )

    if file_kind == "pdf" or (page_count is not None and page_count > 0):
        if page_num is None or page_count is None or not (1 <= page_num <= page_count):
            raise LaceleafError(
                "invalid_argument",
                f"PDF region for {file_name!r} needs page in 1..{page_count}, got {page_num!r}",
            )
        return file_name, page_num, page_ref(file_ref_str, page_num)
    if file_kind == "image" or Path(str(blob_name or file_name)).suffix.lower() in IMAGE_SUFFIXES:
        if page_num is not None:
            raise LaceleafError("invalid_argument", f"image region for {file_name!r} cannot specify page={page_num!r}")
        return file_name, None, file_ref_str
    raise LaceleafError("invalid_argument", f"regions() only supports PDF pages and images, not {file_name!r} ({file_kind!r})")


def _saved_regions(
    pin: _Pinned,
    target: str | Relation,
    *,
    box_col: str | None,
    files: str | None,
) -> Relation:
    src_table = _read_region_source(pin, target)
    cols = list(src_table.column_names)
    if "unit_ref" not in cols:
        raise LaceleafError("no_unit_ref", "the selection has no unit_ref column")
    rows = src_table.to_pylist()
    mode, chosen_col = _detect_box_mode(pin, target, cols, rows, box_col)

    collections = _pin_collections(pin, files)
    cite_info = _fetch_region_cites(pin, rows, chosen_col) if mode == "cite" and rows and chosen_col is not None else {}
    by_file_ref, by_file_name = _index_region_files(pin, collections) if rows else ({}, {})

    reserved = {"unit_ref", "file", "page", "x0", "y0", "x1", "y1", "_target_ref"}
    extra_cols = [c for c in cols if c not in reserved]
    out_records: list[dict[str, Any]] = []
    for idx, r in enumerate(rows):
        src_uref = r.get("unit_ref")
        if not isinstance(src_uref, str) or not src_uref:
            raise LaceleafError("invalid_argument", f"row {idx} has missing or non-string unit_ref")
        rect, cit_target, cit_page = _extract_saved_region_box(idx, r, mode, chosen_col, cite_info)
        file_name, page_num, target_ref = _resolve_saved_region_target(
            idx, r, cit_target, cit_page, by_file_ref, by_file_name,
        )
        out_records.append({
            "unit_ref": region_unit_ref(src_uref),
            **{c: r.get(c) for c in extra_cols},
            "file": file_name,
            "page": page_num,
            "x0": rect[0],
            "y0": rect[1],
            "x1": rect[2],
            "y1": rect[3],
            "_target_ref": target_ref,
        })

    extra_fields = [src_table.schema.field(c) for c in extra_cols]
    out_schema = pa.schema([
        pa.field("unit_ref", pa.string()),
        *extra_fields,
        pa.field("file", pa.string()),
        pa.field("page", pa.int64()),
        pa.field("x0", pa.float64()),
        pa.field("y0", pa.float64()),
        pa.field("x1", pa.float64()),
        pa.field("y1", pa.float64()),
        pa.field("_target_ref", pa.string()),
    ])
    table = pa.Table.from_pylist(out_records, schema=out_schema)
    return _declare(
        pin.relation(pin.cur.from_arrow(table)),
        target,
        {"split": "regions", "box": box_col, "files": files},
    )


def regions(
    bucket: Bucket,
    target: str | Relation,
    *,
    box: Sequence[float] | Box | str | None = None,
    files: str | None = None,
) -> Relation:
    """2D spatial `Region` units over PDF pages or standalone images.

    - With `box=(x0, y0, x1, y1)` or `laceleaf.Box(...)`: applies a fixed template box over every PDF page
      and standalone image selected by `target` (a collection, view, SELECT, `b.pages(...)`, or filtered `Relation`).
    - With `box=None` (or `box="<col>"`): reads saved/dynamic per-page or per-image boxes from a saved
      table, layer, view, SELECT, or `Relation` with `x0, y0, x1, y1`, a `box`/`bbox` column, or a `Box`
      `Citation` column.
    """
    check_owner(bucket, target)
    pin = _pin(bucket, target)
    if box is not None and not isinstance(box, str):
        rect = _parse_region_box(box, "box")
        box_hash = digest(*rect, size=6)
        sql = _template_regions_sql(pin, target, rect, box_hash)
        return _declare(
            pin.relation(pin.cur.sql(sql)),
            target,
            {"split": "regions", "box": list(rect), "files": files},
        )
    return _saved_regions(pin, target, box_col=box, files=files)


# ---- chunks ----------------------------------------------------------------------------------------------

_PDF_TEXT_FIRST = (
    "a PDF page's text only exists once PDFium or OCR has read it: put it in a layer, then chunk that layer, as in\n"
    "    b.run(laceleaf_tools.ocr_pages(), over=b.pages('pdfs'), into='page_text')\n"
    "    b.chunks('page_text', chars=1000)"
)


_NAME_THE_SOURCE = ("name the table, layer, file collection or recipe that stores the text, and filter it with "
                    "where=, as in b.chunks('docs', where='id > 1')")


def check_chunking(chars: object, overlap: object, field: object, where: object) -> None:
    if type(chars) is not int or chars < 1:
        raise LaceleafError("invalid_argument", f"chars must be a positive integer, not {chars!r}")
    if type(overlap) is not int or not 0 <= overlap < chars:
        raise LaceleafError("invalid_argument", f"overlap must be an integer from 0 to chars - 1 ({chars - 1}), not {overlap!r}")
    if not isinstance(field, str) or not re.fullmatch(FIELD_RE, field):
        raise LaceleafError("invalid_argument", f"field must name a text column, not {field!r}")
    if where is not None and (not isinstance(where, str) or not where.strip()):
        raise LaceleafError("invalid_argument", "where= is a SQL condition string")


def _stored_view_sources(pin: _Pinned, name: str) -> list[str]:
    """Stored chunkable sources (table, layer or file collection) a saved view reads, transitively."""
    seen: set[str] = set()
    sources: list[str] = []

    def walk(rel_name: str) -> None:
        if rel_name in seen or rel_name not in pin.relations:
            return
        seen.add(rel_name)
        kind = pin.kind(rel_name)
        if kind == "view":
            for dep in sorted(pin.relations[rel_name].dependencies):
                walk(dep)
        elif kind is not None:
            sources.append(rel_name)

    walk(name)
    return sources


def chunk_source(pin: _Pinned, source: str | Relation) -> str:
    """The name of the table, layer or text-file collection a chunks() source names. Chunks read the text it
    stores, so a SELECT, a saved view, or a filtered or projected Relation is refused."""
    check_owner(pin.bucket, source)
    if isinstance(source, str):
        name = _relation_name(source)
        if name is None:
            raise LaceleafError("invalid_argument", f"chunks() takes a name, not a SELECT: {_NAME_THE_SOURCE}")
    else:
        meta = _meta(source)
        found = meta.collection or meta.recipe
        if found is None:
            if {"page", "page_count"} <= set(source.columns):
                raise LaceleafError("invalid_argument", f"chunks() cuts stored text, and these are PDF pages: {_PDF_TEXT_FIRST}")
            raise LaceleafError("invalid_argument", "chunks() takes a whole relation or its name, not a filtered or "
                             f"derived selection: {_NAME_THE_SOURCE}")
        name = found
    kind = pin.kind(name)
    if kind is None:
        raise LaceleafError("unknown_name", f"there is no table, layer or file collection named {name!r} in this bucket")
    if kind == "view":
        stored = _stored_view_sources(pin, name)
        if len(stored) != 1:
            raise LaceleafError("invalid_argument", f"{name!r} is a saved view, whose text can be made in SQL: {_NAME_THE_SOURCE}")
        target = stored[0]
        if pin.kind(target) == "collection":
            hint = f"pass the stored file collection {target!r} instead (e.g. b.chunks({target!r}) or b.chunks({target!r}, where=...))"
        else:
            hint = f"pass the stored {pin.kind(target)} {target!r} instead, and filter with where= (e.g. b.chunks({target!r}, where=...))"
        raise LaceleafError("invalid_argument", f"{name!r} is a saved view over {target!r}, whose text can be made in SQL: {hint}")
    return name


def chunk_fields(pin: _Pinned, name: str) -> list[str]:
    """The text fields a chunks() source stores: a text file's `text`, or a table's or layer's own text columns
    (not carried source keys, citation columns, or laceleaf fixed columns)."""
    from ..pipeline import recipes
    from ..schema import LAYER_FIXED

    desc = pin.relations[name]
    kind = pin.kind(name)
    if kind == "collection":
        return [] if desc.meta.get("made_for") else ["text"]
    if kind == "layer":
        stage = desc.meta.get("stage")
        if desc.policy == "view" and isinstance(stage, list) and len(stage) == 2:
            with recipes.reading(pin.bucket) as ctx:
                rid = recipes.resolve(ctx, str(stage[0]), str(stage[1]))
                rec = ctx.recipes.get(str(rid)) if rid is not None else None
            if rec is not None:
                return [
                    str(c)
                    for c, t in (rec.get("columns") or ())
                    if str(t) in ("str", "VARCHAR") and re.fullmatch(FIELD_RE, str(c))
                ]
        source_keys = {str(k[0]).lower() for k in (desc.meta.get("source_keys") or ()) if k}
        made_cols = {
            str(r.meta["made_col"]).lower()
            for r in (pin.relations or {}).values()
            if r.meta.get("made_for") == name and isinstance(r.meta.get("made_col"), str)
        }
        skip_low = {c.lower() for c in LAYER_FIXED} | {c.lower() for c in desc.cite_columns} | source_keys | made_cols
        return [
            c
            for c, t in desc.schema
            if t.upper() == "VARCHAR"
            and c.lower() not in skip_low
            and not c.startswith("_laceleaf")
            and re.fullmatch(FIELD_RE, c)
        ]
    skip = {*desc.cite_columns, "unit_ref", "input_unit_ref"}
    return [c for c, t in desc.schema
            if t.upper() == "VARCHAR" and c not in skip and not c.startswith("_laceleaf") and re.fullmatch(FIELD_RE, c)]


def chunks(bucket: Bucket, source: str | Relation, *, chars: int, overlap: int, field: str,
           where: str | None) -> Relation:
    """The `chars`-character windows, each starting `chars - overlap` after the last, of the text `field`
    stores in the rows of `source` that `where=` (a SQL condition on them) keeps. `source` names a table, a
    layer or a collection (its text files), or is that whole Relation. A chunk is its parent's unit_ref, the
    field and the window, and is current while its parent is; nothing runs until a tool does (`text_chunks`
    keeps them as rows). Offsets count code points."""
    check_chunking(chars, overlap, field, where)
    pin = _pin(bucket)
    name = chunk_source(pin, source)
    held = None if isinstance(source, str) else _meta(source).rev_handle
    if held is not None and held.revision != pin.handle.revision:
        raise LaceleafError("invalid_argument", f"this Relation was read before the bucket changed, and chunks() cuts the "
                         f"text {name!r} stores now: pass the name {name!r}, or read it again")
    fields = chunk_fields(pin, name)
    if field not in fields:
        raise LaceleafError("invalid_argument", f"{name!r} stores no text field {field!r} to chunk; its text fields are "
                         f"{', '.join(map(repr, sorted(fields))) or 'none'}")
    src = duckdb_ref(name)
    cond = "true"
    if where is not None:
        _validate_single_select(pin.cur, f"SELECT * FROM {src} WHERE (\n{where}\n)")
        cond = f"(\n{where}\n)"
    if pin.kind(name) == "collection":
        with suppress(duckdb.CatalogException, duckdb.NotImplementedException):
            # a text file's text; the function lives as long as the revision's connection
            pin.cur.create_function("laceleaf_text", _read_text, [duckdb.sqltype("VARCHAR")],
                                    duckdb.sqltype("VARCHAR"), side_effects=False, null_handling=duckdb.func.SPECIAL)
        blob = f"{lit(str(bucket.core.root / 'blobs') + '/')} || blob"
        rows = f"SELECT unit_ref, 'text' AS chunk_field, laceleaf_text({blob}) AS text FROM {src} WHERE kind = 'text' AND {cond}"
    else:
        rows = f"SELECT unit_ref, {lit(field)} AS chunk_field, {q(field)} AS text FROM {src} WHERE {cond}"
    try:
        rel = pin.cur.sql(_chunks_sql(f"({rows})", chars, overlap))
    except duckdb.Error as e:
        raise LaceleafError("invalid_sql", f"where= does not bind over {name!r}: {e}") from e
    out = pin.relation(rel)
    _declare(out, name, {"split": "chunks", "field": field, "chars": chars, "overlap": overlap, "where": where})
    return out


@tool(columns={"text": str})
def text_chunks(chunk: Chunk) -> dict[str, Any]:
    """A chunk of `b.chunks(...)` as a row: its text, citing its window of the parent. The layer keeps the
    window as `chunk_field`, `char_start` and `char_end` (code points), after the parent's own keys."""
    if not isinstance(chunk, Chunk):
        raise LaceleafError("invalid_argument", "text_chunks runs over the chunks of b.chunks(...)")
    return {"text": chunk.text, "cite": chunk.cite()}


# ---- frames ----------------------------------------------------------------------------------------------

def _micros(value: object, label: str, *, per_second: bool = False) -> int:
    """Whole microseconds in a step of `value` seconds (or of a second over `value`), from 1 to under 2**62."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real) or not 0 < value < math.inf:
        raise LaceleafError("invalid_argument", f"{label} must be a positive finite number, not {value!r}")
    try:
        step_us = round((1.0 / float(value) if per_second else float(value)) * 1_000_000)
    except OverflowError:
        step_us = MAX_STEP_US
    if not 1 <= step_us < MAX_STEP_US:
        raise LaceleafError("invalid_argument", f"{label}={value!r} gives a step outside one microsecond to 2**62 microseconds")
    return step_us


def frame_step(every: object, fps: object) -> int:
    """Whole microseconds between samples."""
    if every is not None and fps is not None:
        raise LaceleafError("invalid_argument", "pass every= or fps=, not both")
    if every is None and fps is None:
        raise LaceleafError("invalid_argument", "pass every= seconds or fps=; run laceleaf_tools.video_frames over the files for every frame")
    return _micros(every, "every") if fps is None else _micros(fps, "fps", per_second=True)


def from_declaration(bucket: Bucket, split: Mapping[str, Any]) -> Relation:
    """The selection a splitter declaration (a Relation's `split` metadata) makes over the bucket as it is now."""
    source, kind = split["source"], split["split"]
    if kind == "chunks":
        return chunks(bucket, source, chars=split["chars"], overlap=split["overlap"], field=split["field"],
                      where=split.get("where"))
    if kind == "pages":
        return pages(bucket, source)
    if kind == "clips":
        return clips(bucket, source, seconds=split["seconds"], files=split.get("files"))
    if kind == "frames":
        return frames(bucket, source, every=split["seconds"], fps=None)
    if kind == "regions":
        return regions(bucket, source, box=split.get("box"), files=split.get("files"))
    raise LaceleafError("invalid_argument", f"unknown splitter declaration {kind!r}")
