"""Citation minting, validation, collision checks, and transactional registry upserts."""
from __future__ import annotations

import copy
import dataclasses
import uuid
import weakref
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from contextlib import closing, nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import duckdb
import pyarrow as pa

from ..errors import LaceleafError
from ..media import blobs
from ..media.blobs import IMAGE_SUFFIXES, image_size
from ..media.byte_facts import page_size
from ..schema import lit, q
from ..storage.catalog import RelationDescriptor, Revision, Transaction
from ..storage.graph import duckdb_ref, evidence_name, evidence_owner
from ..storage.refs import page_ref, parse_file_unit, parse_region
from ..storage.row_types import _ROW_DELETED, _ROW_HASH, _ROW_SEQ, _row_hash, _rows_to_arrow, arrow_to_row_list
from ..units import (
    Box,
    Citation,
    Location,
    TextSpan,
    TimeRange,
    WholeFile,
    WholeUnit,
    _parse_finite_float,
    citation_ref,
    format_cell,
    locate,
    locate_pieces,
    plugins,
)
from .read import (
    _FILE_UNIT_COLS,
    _attach_chain_and_page,
    _citation_read_targets,
    _find_carried_cites,
    _is_cite_carried,
    _lookup_unit,
    _lookup_units_many,
    _read_file_text,
    _row_parent_cite,
    _span_in_bounds,
    _unit_lookup_targets,
)
from .sql import (
    ATTACHED_PREFIX,
    CITATION_REGISTRY_NAME,
    REGISTRY_SCHEMA,
    SYNTHETIC_UNIT_PREFIX,
    _is_list_type,
    _schema_types,
    is_internal_name,
    is_synthetic_unit_ref,
)

if TYPE_CHECKING:
    from ..core.engine import Core


def _citation_to_record(cite: Citation) -> dict[str, Any]:
    kind, version, loc_json = plugins.serialize_location(cite.location)
    meta_json = plugins.canonical_json(cite.meta, "meta") if cite.meta is not None else None
    return {
        "cite": cite.ref, "target_unit_ref": cite.unit_ref, "source": cite.found_in,
        "kind": kind, "version": version, "location_json": loc_json, "quote": cite.quote,
        "label": cite.label, "meta_json": meta_json,
    }


def _cite_item(item: Any) -> Any:
    """A citation cell item, with the dict form `Relation.to_records()` gives read as its `ref`."""
    return item["ref"] if isinstance(item, Mapping) and isinstance(item.get("ref"), str) else item


def _iter_cite_items(rows: Sequence[Mapping[str, Any]], eff_cites: Sequence[str]) -> list[Any]:
    return [
        _cite_item(x) for r in rows for c in eff_cites if (v := r.get(c)) is not None for x in (v if isinstance(v, list) else (v,))
    ]


def _prepare_citation_targets(tx: Transaction, rows: Sequence[Mapping[str, Any]], eff_cites: Sequence[str]) -> list[str]:
    has_stored_str = False
    direct: list[str] = []
    for item in _iter_cite_items(rows, eff_cites):
        if isinstance(item, Citation):
            if item.ref.startswith(ATTACHED_PREFIX):
                return _citation_read_targets(tx, include_views=True)
            direct.extend(_unit_lookup_targets(tx, item.unit_ref))
        elif isinstance(item, str):
            if item.startswith(ATTACHED_PREFIX):
                return _citation_read_targets(tx, include_views=True)
            if is_synthetic_unit_ref(item):
                direct.extend(_unit_lookup_targets(tx, item[len(SYNTHETIC_UNIT_PREFIX):]))
            else:
                has_stored_str = True
    return _citation_read_targets(tx) if has_stored_str else list(dict.fromkeys(direct))


def _clip_window(rec: Mapping[str, Any], clip: int, step_us: int) -> tuple[float, float]:
    dur_us = round(float(rec["duration"]) * 1_000_000)
    count = 1 + (dur_us - 1) // step_us
    return (clip * step_us) / 1_000_000.0, (dur_us if clip == count - 1 else (clip + 1) * step_us) / 1_000_000.0


def _check_loc_unit(loc: Location, rec: Mapping[str, Any], is_files: bool, ref: str) -> None:
    spec = plugins.location_spec_for_instance(loc)
    if spec is not None and spec.readable_against is not None and not spec.readable_against(loc, rec, is_files):
        raise LaceleafError("citation_mismatch", f"location {type(loc).__name__} is invalid for unit {ref!r}")


@dataclasses.dataclass(frozen=True, slots=True)
class _CiteArgs:
    quote: str | None = None
    page: int | None = None
    bbox: Sequence[float] | None = None
    t0: float | None = None
    t1: float | None = None
    at: int | None = None
    start: int | None = None
    end: int | None = None
    field: str | None = None
    spans: Sequence[tuple[int, int]] | None = None
    location: Location | None = None
    label: str | None = None
    meta: dict[str, Any] | None = None


@dataclasses.dataclass(frozen=True, slots=True)
class _FileCiteCtx:
    rec: Mapping[str, Any]
    parsed: Any
    blob_path: str | None
    clip_win: tuple[float, float] | None
    eff_page: int | None
    target_uref: str
    file_kind: Any
    dur: float | None


def _validate_text_span(full_text: str, location: TextSpan, quote: str | None) -> tuple[TextSpan, str]:
    if not _span_in_bounds(location, full_text):
        raise LaceleafError("citation_mismatch", f"span out of bounds for text length {len(full_text)}")
    derived = location.quote_of(full_text)
    if quote is not None and quote != derived:
        raise LaceleafError("citation_mismatch", f"explicit quote {quote!r} conflicts with source text {derived!r}")
    return location, derived


def _locate_text_span(
    full_text: str,
    args: _CiteArgs,
    *,
    field: str | None,
    page: int | None,
) -> tuple[TextSpan, str]:
    if isinstance(args.location, TextSpan):
        return _validate_text_span(full_text, args.location, args.quote)
    if args.spans is not None:
        if any(v is not None for v in (args.at, args.start, args.end)):
            raise LaceleafError("citation_mismatch", "spans= cannot be combined with at=, start= or end=")
        located = locate_pieces(full_text, args.quote, args.spans)
        loc = TextSpan(located.start, located.end, field=field, page=page, spans=located.spans)
        return loc, loc.quote_of(full_text)
    s0, e0 = locate(full_text, args.quote, args.at, args.start, args.end)
    return TextSpan(s0, e0, field=field, page=page), full_text[s0:e0]


def _cite_cursor_targets(active_rev: Revision, unit_ref: str, desc_pre: RelationDescriptor) -> list[str]:
    lookup_targets = _unit_lookup_targets(active_rev, unit_ref)
    qdesc = active_rev.relations.get(lookup_targets[0], desc_pre) if lookup_targets else desc_pre
    may_have_parent = bool(desc_pre.cite_columns) or (
        desc_pre.policy == "files" and any(c in ("parent", "cite") for c, _ in qdesc.schema)
    )
    return _citation_read_targets(active_rev) if may_have_parent else lookup_targets


def _resolve_file_page(
    parsed_page: int | None,
    page: int | None,
    location: Location | None,
    page_count: int | None,
) -> int | None:
    loc_page = location.page if isinstance(location, (TextSpan, Box)) else None
    pages = [p for p in (parsed_page, page, loc_page) if p is not None]
    for p in pages:
        if type(p) is not int or p < 1 or page_count is None or p > page_count:
            raise LaceleafError("citation_mismatch", f"invalid page={p!r}")
    if len(set(pages)) > 1:
        raise LaceleafError("citation_mismatch", f"conflicting page values: unit_ref={parsed_page}, page={page}, location.page={loc_page}")
    return pages[0] if pages else None


def _box_dimensions(blob_path: str | None, eff_page: int | None, file_kind: Any) -> tuple[Any, Any]:
    if not (blob_path and Path(blob_path).is_file()):
        return None, None
    if eff_page is not None:
        return page_size(blob_path, eff_page)
    if file_kind == "image" or Path(blob_path).suffix.lower() in IMAGE_SUFFIXES:
        return image_size(blob_path)
    return None, None


def _resolve_file_location_obj(ctx: _FileCiteCtx, args: _CiteArgs) -> tuple[str, Location, str | None, str | None]:
    location = args.location
    assert location is not None
    if any(v is not None for v in (args.bbox, args.t0, args.t1, args.at, args.start, args.end, args.spans)):
        raise LaceleafError("citation_mismatch", "location= cannot be combined with bbox, time-range, or text-span arguments")
    if isinstance(location, WholeUnit) or not plugins.is_valid_location(location):
        raise LaceleafError("citation_mismatch", f"file citations cannot use {type(location).__name__}")
    if isinstance(location, (TextSpan, Box)) and ctx.eff_page != location.page:
        location = dataclasses.replace(location, page=ctx.eff_page)
    if isinstance(location, TextSpan):
        if ctx.clip_win is not None or (ctx.eff_page is None and ctx.file_kind != "text"):
            raise LaceleafError("citation_mismatch", f"file-level text spans require kind='text' (got {ctx.file_kind!r}); pass page=")
        if ctx.eff_page is None and location.field is None:
            location = dataclasses.replace(location, field="text")
        text_val = _read_file_text(ctx.blob_path, ctx.eff_page)
        loc, quote_val = _validate_text_span(text_val, location, args.quote)
        return ctx.target_uref, loc, quote_val, text_val
    if args.quote is not None and isinstance(location, WholeFile):
        raise LaceleafError("citation_mismatch", "whole-file citations cannot carry a quote")
    target_uref = ctx.target_uref
    if ctx.clip_win is not None and isinstance(location, TimeRange):
        if not (ctx.clip_win[0] <= location.t0 < location.t1 <= ctx.clip_win[1]):
            raise LaceleafError("citation_mismatch", f"time range [{location.t0}, {location.t1}) outside clip window [{ctx.clip_win[0]}, {ctx.clip_win[1]}]")
        assert ctx.parsed is not None
        target_uref = ctx.parsed.file_ref
    if isinstance(location, Box) and (location.width is None or location.height is None):
        bw, bh = _box_dimensions(ctx.blob_path, ctx.eff_page, ctx.file_kind)
        if bw is not None or bh is not None:
            location = dataclasses.replace(
                location,
                width=location.width if location.width is not None else bw,
                height=location.height if location.height is not None else bh,
            )
    _check_loc_unit(location, ctx.rec, True, target_uref)
    return target_uref, location, args.quote, None


def _resolve_file_bbox(ctx: _FileCiteCtx, args: _CiteArgs) -> tuple[str, Location, str | None, str | None]:
    if ctx.clip_win is not None or any(v is not None for v in (args.t0, args.t1, args.at, args.start, args.end, args.field, args.spans)):
        raise LaceleafError("citation_mismatch", "bbox citations cannot be combined with text-span or time-range arguments")
    bbox = args.bbox
    if isinstance(bbox, (str, bytes)) or not isinstance(bbox, Sequence) or len(bbox) != 4:
        raise LaceleafError("citation_mismatch", "bbox must have 4 coordinates")
    x0, y0, x1, y1 = (_parse_finite_float(v, "bbox coordinates must be finite real numbers in [0, 1]") for v in bbox)
    bw, bh = _box_dimensions(ctx.blob_path, ctx.eff_page, ctx.file_kind)
    loc = Box(x0, y0, x1, y1, page=ctx.eff_page, width=bw, height=bh)
    _check_loc_unit(loc, ctx.rec, True, ctx.target_uref)
    return ctx.target_uref, loc, args.quote, None


def _resolve_file_time_range(ctx: _FileCiteCtx, args: _CiteArgs) -> tuple[str, Location, str | None, str | None]:
    if any(v is not None for v in (args.page, args.at, args.start, args.end, args.field, args.spans)):
        raise LaceleafError("citation_mismatch", "time-range citations take only quote, t0= and t1=")
    win = ctx.clip_win or (0.0, ctx.dur or 0.0)
    if args.t0 is None and args.t1 is None:
        loc = TimeRange(win[0], win[1])
    elif args.t0 is None or args.t1 is None:
        raise LaceleafError("citation_mismatch", f"invalid time range ({args.t0!r}, {args.t1!r})")
    else:
        loc = TimeRange(_parse_finite_float(args.t0, "t0 must be finite"), _parse_finite_float(args.t1, "t1 must be finite"))
        if ctx.clip_win is not None and not (win[0] <= loc.t0 < loc.t1 <= win[1]):
            raise LaceleafError("citation_mismatch", f"time range [{loc.t0}, {loc.t1}) outside clip window [{win[0]}, {win[1]}]")
    target_uref = ctx.parsed.file_ref if (ctx.clip_win is not None and ctx.parsed is not None) else ctx.target_uref
    _check_loc_unit(loc, ctx.rec, True, target_uref)
    return target_uref, loc, args.quote, None


class _QuoteNotOnPage(Exception):
    """A plain quote is not in a PDF page's own text layer; `cite` then looks for it in the page's OCR text rows."""

    def __init__(self, page_unit: str, error: LaceleafError) -> None:
        super().__init__(error.message)
        self.page_unit = page_unit
        self.error = error


def _page_text_rows(
    core: Core, con: duckdb.DuckDBPyConnection | None, rev: Revision, page_unit: str,
) -> list[tuple[str, str]]:
    """`(unit_ref, text)` of every stored row read from `page_unit` that has a `text` column, such as OCR rows."""
    names = [
        name for name, desc in rev.relations.items()
        if desc.policy in ("keyed", "derived") and not is_internal_name(name)
        and {"text", "input_unit_ref"} <= {c for c, _ in desc.schema}
    ]
    if not names:
        return []
    con_ctx: Any = closing(con.cursor()) if con is not None else core._read_cursor(rev, targets=names)
    out: list[tuple[str, str]] = []
    with con_ctx as cur:
        for name in sorted(names):
            rows = cur.execute(
                f"SELECT unit_ref, text FROM {duckdb_ref(name, rev.relations[name])} "
                "WHERE input_unit_ref = ? AND text IS NOT NULL ORDER BY unit_ref",
                [page_unit],
            ).fetchall()
            out.extend((str(u), str(t)) for u, t in rows)
    return out


def _page_text_row_for_quote(
    core: Core, con: duckdb.DuckDBPyConnection | None, rev: Revision, miss: _QuoteNotOnPage, quote: str,
) -> str:
    """The one OCR text row of the page that holds `quote`, or the page's own error naming the calls that work."""
    found: list[str] = []
    ambiguous: list[str] = []
    for row_ref, text in _page_text_rows(core, con, rev, miss.page_unit):
        try:
            locate(text, quote, None, None, None)
        except LaceleafError as exc:
            if exc.code == "citation_ambiguous":
                ambiguous.append(row_ref)
            continue
        found.append(row_ref)
    if len(found) == 1 and not ambiguous:
        return found[0]
    if not found and len(ambiguous) == 1:
        raise LaceleafError(
            "citation_ambiguous",
            f"{quote!r} is not in the text layer of PDF page {miss.page_unit!r}; it occurs more than once in that "
            f"page's text row {ambiguous[0]!r}: say which with b.cite({ambiguous[0]!r}, quote={quote!r}, at=<offset>)",
        )
    if found or ambiguous:
        calls = "; ".join(f"b.cite({r!r}, quote={quote!r})" for r in found + ambiguous)
        raise LaceleafError(
            "citation_ambiguous",
            f"{quote!r} is not in the text layer of PDF page {miss.page_unit!r} but is in several of its text rows; "
            f"cite one: {calls}",
        )
    raise miss.error


def _build_file_citation(
    core: Core,
    desc: RelationDescriptor,
    rec: Mapping[str, Any],
    parsed_page: int | None,
    unit_ref: str,
    args: _CiteArgs,
) -> Citation:
    source_name = str(rec.get("file") or desc.name)
    blob_path = str(core.root / "blobs" / str(rec["blob"])) if rec.get("blob") else None
    if blob_path is not None:
        blobs.check_linked(blob_path)   # a new citation needs the bytes it points into
    rel_name = unit_ref.partition(":")[0]
    parsed = parse_file_unit(rel_name, unit_ref)
    clip_win = _clip_window(rec, parsed.clip, parsed.step_us) if (parsed and parsed.clip is not None and parsed.step_us is not None) else None
    if parsed_page is not None and (args.t0 is not None or args.t1 is not None):
        raise LaceleafError("citation_mismatch", "page citations do not accept time bounds")
    pc = int(rec["page_count"]) if rec.get("page_count") is not None else None
    eff_page = _resolve_file_page(parsed_page, args.page, args.location, pc)
    target_uref = page_ref(unit_ref, eff_page) if (eff_page is not None and parsed_page is None) else unit_ref
    file_kind = rec.get("kind")
    dur = float(rec["duration"]) if rec.get("duration") is not None else None
    ctx = _FileCiteCtx(rec, parsed, blob_path, clip_win, eff_page, target_uref, file_kind, dur)

    if args.location is not None:
        target_uref, loc, quote_val, text_val = _resolve_file_location_obj(ctx, args)
    elif args.bbox is not None:
        target_uref, loc, quote_val, text_val = _resolve_file_bbox(ctx, args)
    elif clip_win is not None or args.t0 is not None or args.t1 is not None or (file_kind in ("audio", "video") and dur is not None and dur > 0):
        target_uref, loc, quote_val, text_val = _resolve_file_time_range(ctx, args)
    elif all(v is None for v in (args.quote, args.at, args.start, args.end, args.spans)):
        loc, quote_val, text_val = WholeFile(), None, None
    else:
        if eff_page is None and file_kind != "text":
            raise LaceleafError("citation_mismatch", f"file-level text spans require kind='text' (got {file_kind!r}); pass page=")
        text_val = _read_file_text(blob_path, eff_page)
        try:
            loc, quote_val = _locate_text_span(text_val, args, field="text" if eff_page is None else None, page=eff_page)
        except LaceleafError as exc:
            plain_quote = all(v is None for v in (args.at, args.start, args.end, args.spans, args.field))
            if eff_page is not None and plain_quote and exc.code == "citation_mismatch":
                raise _QuoteNotOnPage(target_uref, exc) from exc
            raise
    return Citation(
        citation_ref(target_uref, loc, quote=quote_val, label=args.label, meta=args.meta),
        target_uref,
        source_name,
        loc,
        quote=quote_val,
        _text=text_val,
        _path=blob_path,
        label=args.label,
        meta=args.meta,
        _bucket=weakref.ref(core),
        _page=eff_page,
        _file=source_name,
    )


def _resolve_row_text_field(desc: RelationDescriptor, args: _CiteArgs) -> str:
    if isinstance(args.location, TextSpan):
        if args.location.field is None:
            raise LaceleafError("citation_mismatch", "row location= must be TextSpan with explicit field")
        return args.location.field
    if args.field is not None:
        return args.field
    cite_set = set(desc.cite_columns)
    text_cols = [c for c, t in desc.schema if t.upper() == "VARCHAR" and c not in cite_set and c != "input_unit_ref"]
    if len(text_cols) == 1:
        return text_cols[0]
    if "text" in text_cols:
        return "text"
    raise LaceleafError(
        "citation_mismatch",
        f"relation {desc.name!r} has {len(text_cols)} text column(s); pass field= (one of {', '.join(text_cols)})",
    )


def _build_row_citation(
    core: Core,
    desc: RelationDescriptor,
    rec: Mapping[str, Any],
    unit_ref: str,
    args: _CiteArgs,
) -> Citation:
    if any(v is not None for v in (args.page, args.bbox, args.t0, args.t1)):
        raise LaceleafError("citation_mismatch", "row citations do not accept page, bbox, t0, or t1")
    if args.location is not None and any(v is not None for v in (args.at, args.start, args.end, args.spans, args.field)):
        raise LaceleafError("citation_mismatch", "location= cannot be combined with text-span arguments")
    parent = _row_parent_cite(desc, rec)
    bucket_ref: Any = weakref.ref(core)
    if args.location is None and all(v is None for v in (args.quote, args.at, args.start, args.end, args.field, args.spans)):
        loc = WholeUnit()
        return Citation(citation_ref(unit_ref, loc, label=args.label, meta=args.meta), unit_ref, desc.name, loc, parent=parent, label=args.label, meta=args.meta, _bucket=bucket_ref)
    if args.location is not None and not isinstance(args.location, TextSpan):
        if isinstance(args.location, (WholeUnit, WholeFile, Box, TimeRange)) or not plugins.is_valid_location(args.location):
            raise LaceleafError("citation_mismatch", f"row citations cannot use {type(args.location).__name__}")
        _check_loc_unit(args.location, rec, False, unit_ref)
        return Citation(citation_ref(unit_ref, args.location, quote=args.quote, label=args.label, meta=args.meta), unit_ref, desc.name, args.location, quote=args.quote, parent=parent, label=args.label, meta=args.meta, _bucket=bucket_ref)
    target_field = _resolve_row_text_field(desc, args)
    if target_field not in rec or rec[target_field] is None:
        raise LaceleafError("citation_mismatch", f"field {target_field!r} is missing or null on {unit_ref!r}")
    full_text = format_cell(rec[target_field])
    loc, quote_val = _locate_text_span(full_text, args, field=target_field, page=None)
    return Citation(citation_ref(unit_ref, loc, label=args.label, meta=args.meta), unit_ref, desc.name, loc, quote=quote_val, _text=full_text, parent=parent, label=args.label, meta=args.meta, _bucket=bucket_ref)


def cite(
    core: Core, unit_ref: str, quote: str | None = None, *, page: int | None = None,
    bbox: Sequence[float] | None = None, t0: float | None = None, t1: float | None = None,
    at: int | None = None, start: int | None = None, end: int | None = None,
    field: str | None = None, spans: Sequence[tuple[int, int]] | None = None,
    location: Location | None = None, label: str | None = None, meta: Mapping[str, Any] | None = None,
    rev: Revision | None = None, con: duckdb.DuckDBPyConnection | None = None,
) -> Citation:
    """Mint a verified `Citation` for a local `unit_ref: str`."""
    if not isinstance(unit_ref, str) or not unit_ref:
        raise LaceleafError("invalid_argument", f"cite() requires a non-empty unit_ref string, not {type(unit_ref).__name__}")
    rel_name, sep, _ = unit_ref.partition(":")
    if not sep:
        raise LaceleafError("unknown_ref", f"{unit_ref!r} is not a valid unit_ref")
    meta_dict = copy.deepcopy(dict(meta)) if meta is not None else None
    args = _CiteArgs(
        quote=quote, page=page, bbox=bbox, t0=t0, t1=t1, at=at, start=start, end=end,
        field=field, spans=spans, location=location, label=label, meta=meta_dict,
    )

    rev_ctx = nullcontext(rev) if rev is not None else core._read_rev()
    with rev_ctx as active_rev:
        if rel_name not in active_rev.relations or is_internal_name(rel_name):
            raise LaceleafError("unknown_ref", f"unknown relation {rel_name!r} in unit_ref {unit_ref!r}")
        desc_pre = active_rev.relations[rel_name]
        con_ctx: Any = (
            closing(con.cursor())
            if con is not None
            else core._read_cursor(active_rev, targets=_cite_cursor_targets(active_rev, unit_ref, desc_pre))
        )
        with con_ctx as active_con:
            found = _lookup_unit(active_con, active_rev, unit_ref)
            if found is None:
                raise LaceleafError("gone", f"unit {unit_ref!r} does not exist in current revision")
            desc, rec, parsed_page = found
            if desc.policy == "files":
                try:
                    citation = _build_file_citation(core, desc, rec, parsed_page, unit_ref, args)
                except _QuoteNotOnPage as miss:
                    assert quote is not None
                    row_ref = _page_text_row_for_quote(core, con, active_rev, miss, quote)
                    return cite(core, row_ref, quote, label=label, meta=meta, rev=active_rev, con=con)
            else:
                citation = _build_row_citation(core, desc, rec, unit_ref, args)

            if not is_synthetic_unit_ref(citation.ref):
                core._unsaved_cites[citation.ref] = _citation_to_record(citation)
            return _attach_chain_and_page(
                core,
                active_con,
                active_rev,
                citation,
                _start_parent_verified=(desc.policy != "files" and citation.parent is not None),
            )


def check_evidence_name_collisions(relations: Mapping[str, RelationDescriptor], name: str, *, has_cite_cols: bool) -> None:
    low = {k.lower(): k for k in relations}
    ev_key = evidence_name(name).lower()
    if has_cite_cols and ev_key in low:
        raise LaceleafError("name_collision", f"cannot declare citation columns on {name!r}: {low[ev_key]!r} already exists")
    if (raw_owner := evidence_owner(name, case_insensitive=True)) is not None:
        owner = low.get(raw_owner.lower())
        if owner is not None and relations[owner].policy != "view" and relations[owner].cite_columns:
            raise LaceleafError("name_collision", f"name {name!r} collides with evidence view of {owner!r}")


def prepare_cite_extra_schema(rows: Sequence[Mapping[str, Any]], cite_columns: Sequence[str], existing: RelationDescriptor | None, extra_schema: Mapping[str, str] | None) -> dict[str, str] | None:
    if not cite_columns:
        return dict(extra_schema) if extra_schema is not None else None
    merged = dict(extra_schema) if extra_schema is not None else {}
    existing_types = _schema_types(existing) if existing is not None else {}
    for col in cite_columns:
        if col in existing_types and existing_types[col].upper() not in ("VARCHAR", "VARCHAR[]", '"NULL"'):
            raise LaceleafError("type_mismatch", f"citation column {col!r} must be VARCHAR or VARCHAR[], not {existing_types[col]!r}")
        if col in merged and merged[col].upper() not in ("VARCHAR", "VARCHAR[]"):
            raise LaceleafError("type_mismatch", f"citation column {col!r} must be VARCHAR or VARCHAR[], not {merged[col]!r}")
        saw_list = any(isinstance(r.get(col), list) for r in rows if r.get(col) is not None)
        saw_scalar = any(not isinstance(r.get(col), list) for r in rows if r.get(col) is not None)
        if saw_list and saw_scalar:
            raise LaceleafError("type_mismatch", f"citation column {col!r} mixes scalar and list values")
        if col not in existing_types and col not in merged:
            merged[col] = "VARCHAR[]" if saw_list else "VARCHAR"
    return merged


def coerce_citations_to_refs(rows: Sequence[Mapping[str, Any]], cite_columns: Sequence[str]) -> list[dict[str, Any]]:
    cite_set = set(cite_columns)
    return [
        {k: (v.ref if isinstance(v, Citation) else ([x.ref if isinstance(x, Citation) else x for x in v] if isinstance(v, list) else v)) if k in cite_set else v for k, v in row.items()}
        for row in rows
    ]


def _resolve_effective_cite_columns(
    relation_name: str,
    cite_columns: Sequence[str],
    existing: RelationDescriptor | None,
    *,
    allow_new_columns: bool,
) -> tuple[str, ...]:
    norm_req = tuple(dict.fromkeys(cite_columns))
    if existing is None:
        return norm_req
    if not allow_new_columns:
        if norm_req and norm_req != existing.cite_columns:
            raise LaceleafError(
                "type_mismatch",
                f"relation {relation_name!r} has cite_columns={existing.cite_columns!r}, not {norm_req!r}",
            )
        return existing.cite_columns
    existing_by_lower = {c.lower(): c for c, _ in existing.schema}
    seen_lower: dict[str, str] = {c.lower(): c for c in existing.cite_columns}
    for c in norm_req:
        low = c.lower()
        if low in existing_by_lower and existing_by_lower[low] != c:
            raise LaceleafError(
                "columns_differ",
                f"relation {relation_name!r} column {existing_by_lower[low]!r} conflicts with {c!r}",
            )
        if low in seen_lower and seen_lower[low] != c:
            raise LaceleafError(
                "columns_differ",
                f"relation {relation_name!r} column {seen_lower[low]!r} conflicts with {c!r}",
            )
        seen_lower[low] = c
    return tuple(dict.fromkeys((*existing.cite_columns, *norm_req)))


def _is_valid_utf8(s: str) -> bool:
    if s.isascii():
        return True
    try:
        s.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _validate_unit_columns(desc: RelationDescriptor, loc: Location) -> tuple[str, ...] | None:
    """Return minimal columns needed from `desc` to validate `loc`, or `None` if a full row is required."""
    spec = plugins.location_spec_for_instance(loc)
    is_files = desc.policy == "files"
    if spec is not None and spec.readable_against is not None and not spec.builtin:
        return None
    if is_files:
        return _FILE_UNIT_COLS
    if isinstance(loc, TextSpan):
        return ("unit_ref", loc.field) if isinstance(loc.field, str) else ("unit_ref",)
    return ("unit_ref",)


def _add_unit_prefetch(
    tx: Transaction,
    cols_sets_by_ref: dict[str, set[str]],
    unit_ref: str,
    *,
    loc: Location | None = None,
) -> None:
    if not _is_valid_utf8(unit_ref):
        return
    rel_name, sep, _ = unit_ref.partition(":")
    if not sep or is_internal_name(rel_name):
        return
    desc = tx.relations.get(rel_name)
    if desc is None or desc.policy == "view":
        return
    cols = (_FILE_UNIT_COLS if desc.policy == "files" else ("unit_ref",)) if loc is None else _validate_unit_columns(desc, loc)
    if cols is None:
        return
    cols_sets_by_ref.setdefault(unit_ref, set()).update(cols)


class _ValidationLookups(NamedTuple):
    stored_targets: dict[str, str]
    carried_cache: dict[str, bool]
    units_by_ref: dict[str, tuple[RelationDescriptor, dict[str, Any], int | None]]


def _prefetch_validation_lookups(
    core: Core,
    con: duckdb.DuckDBPyConnection,
    tx: Transaction,
    items: Sequence[Any],
) -> _ValidationLookups:
    str_refs: list[str] = []
    seen_str: set[str] = set()
    for item in items:
        if (
            isinstance(item, str)
            and not item.startswith(ATTACHED_PREFIX)
            and not is_synthetic_unit_ref(item)
            and _is_valid_utf8(item)
            and item not in seen_str
        ):
            seen_str.add(item)
            str_refs.append(item)

    stored_targets = (
        {
            str(c): str(u)
            for c, u in con.execute(
                f"SELECT cite, target_unit_ref FROM main.{q(CITATION_REGISTRY_NAME)} "
                "WHERE cite IN (SELECT unnest(?::VARCHAR[]))",
                [str_refs],
            ).fetchall()
        }
        if str_refs and CITATION_REGISTRY_NAME in tx.relations
        else {}
    )
    carried_refs = _find_carried_cites(con, tx, stored_targets) if stored_targets else set()
    carried_cache: dict[str, bool] = {c: (c in carried_refs) for c in stored_targets}

    cols_sets_by_ref: dict[str, set[str]] = {}
    for item in items:
        if isinstance(item, Citation):
            if item.ref.startswith(ATTACHED_PREFIX):
                continue
            if item._bucket_id != core.bucket_id or not plugins.is_valid_location(item.location):
                continue
            _add_unit_prefetch(tx, cols_sets_by_ref, item.unit_ref, loc=item.location)
        elif isinstance(item, str):
            if item.startswith(ATTACHED_PREFIX) or not _is_valid_utf8(item):
                continue
            if is_synthetic_unit_ref(item):
                _add_unit_prefetch(tx, cols_sets_by_ref, item[len(SYNTHETIC_UNIT_PREFIX):])
            else:
                if item in stored_targets and carried_cache.get(item):
                    _add_unit_prefetch(tx, cols_sets_by_ref, stored_targets[item])
                if (unsaved := core._unsaved_cites.get(item)) is not None:
                    _add_unit_prefetch(tx, cols_sets_by_ref, str(unsaved["target_unit_ref"]))

    cols_by_unit_ref = {uref: tuple(sorted(cols)) for uref, cols in cols_sets_by_ref.items()}
    units_by_ref = _lookup_units_many(con, tx, cols_by_unit_ref) if cols_by_unit_ref else {}
    return _ValidationLookups(stored_targets, carried_cache, units_by_ref)


def _resolve_unit_for_validation(
    con: duckdb.DuckDBPyConnection,
    tx: Transaction,
    unit_ref: str,
    prefetched_units: Mapping[str, tuple[RelationDescriptor, dict[str, Any], int | None]] | None,
    *,
    loc: Location | None = None,
) -> tuple[RelationDescriptor, dict[str, Any], int | None] | None:
    if not _is_valid_utf8(unit_ref):
        return None
    if prefetched_units is None:
        return _lookup_unit(con, tx, unit_ref)
    rel_name, sep, _ = unit_ref.partition(":")
    if not sep or is_internal_name(rel_name):
        return None
    desc = tx.relations.get(rel_name)
    if desc is None or desc.policy == "view":
        return None
    if loc is not None and _validate_unit_columns(desc, loc) is None:
        return _lookup_unit(con, tx, unit_ref)
    return prefetched_units.get(unit_ref)


@dataclasses.dataclass(frozen=True, slots=True)
class _CiteValidationCtx:
    core: Core
    con: duckdb.DuckDBPyConnection
    tx: Transaction
    lookups: _ValidationLookups
    allowed_forwarded_refs: Mapping[str, AbstractSet[str]] | AbstractSet[str] | None


def _check_undeclared_citation_columns(
    rows: Sequence[Mapping[str, Any]],
    cite_set: AbstractSet[str],
    relation_name: str,
) -> None:
    for row in rows:
        for col, val in row.items():
            if col not in cite_set and (isinstance(val, Citation) or (isinstance(val, list) and any(isinstance(v, Citation) for v in val))):
                raise LaceleafError("invalid_argument", f"column {col!r} on {relation_name!r} is not declared in cite_columns")


def _normalize_row_citations(
    ctx: _CiteValidationCtx,
    row: Mapping[str, Any],
    eff_cites: Sequence[str],
    existing_types: Mapping[str, str],
    new_records: dict[str, dict[str, Any]],
    saved_refs: set[str],
) -> dict[str, Any]:
    out = dict(row)
    src_uref = str(row["input_unit_ref"]) if row.get("input_unit_ref") is not None else None
    for col in eff_cites:
        val = row.get(col)
        if val is None:
            continue
        is_list = isinstance(val, list)
        if col in existing_types and is_list != _is_list_type(existing_types.get(col)):
            raise LaceleafError("type_mismatch", f"citation column {col!r} scalar/list shape does not match existing schema")
        items = val if is_list else [val]
        refs_out: list[str] = []
        for item in items:
            if item is None:
                raise LaceleafError("citation_mismatch", f"citation list in {col!r} cannot contain None")
            r_str, rec = _validate_one_cite(ctx, item, src_uref)
            refs_out.append(r_str)
            saved_refs.add(r_str)
            if rec is not None:
                new_records[r_str] = rec
        out[col] = refs_out if is_list else refs_out[0]
    return out


def prepare_and_register_citations(
    core: Core, tx: Transaction, rows: Sequence[Mapping[str, Any]], *, relation_name: str,
    cite_columns: Sequence[str], existing: RelationDescriptor | None,
    allowed_forwarded_refs: Mapping[str, AbstractSet[str]] | AbstractSet[str] | None = None,
    allow_new_columns: bool = False,
) -> tuple[list[dict[str, Any]], set[str]]:
    """Validate citation cells against `tx` and upsert `_laceleaf_citations` inside `tx`."""
    eff_cites = _resolve_effective_cite_columns(
        relation_name, cite_columns, existing, allow_new_columns=allow_new_columns
    )
    _check_undeclared_citation_columns(rows, set(eff_cites), relation_name)
    if not eff_cites or not rows:
        return [dict(r) for r in rows], set()

    with core._read_cursor(tx, targets=_prepare_citation_targets(tx, rows, eff_cites)) as con:
        all_items = _iter_cite_items(rows, eff_cites)
        lookups = _prefetch_validation_lookups(core, con, tx, all_items)
        ctx = _CiteValidationCtx(core, con, tx, lookups, allowed_forwarded_refs)
        new_records: dict[str, dict[str, Any]] = {}
        saved_refs: set[str] = set()
        existing_types = _schema_types(existing) if existing is not None else {}
        normalized = [
            _normalize_row_citations(ctx, row, eff_cites, existing_types, new_records, saved_refs)
            for row in rows
        ]

    if new_records:
        _upsert_registry_in_tx(core, tx, list(new_records.values()))
    return normalized, saved_refs


def _citation_object_lookup_keys(item: Citation) -> tuple[str, ...]:
    """Evidence-table cite keys that authorize `item` under `_citation_object_allowed`."""
    keys = [item.ref, f"{SYNTHETIC_UNIT_PREFIX}{item.unit_ref}"]
    rel_name, sep, _ = item.unit_ref.partition(":")
    if sep:
        parsed = parse_file_unit(rel_name, item.unit_ref)
        if parsed is not None:
            parent_key = f"{SYNTHETIC_UNIT_PREFIX}{parsed.file_ref}"
            if parent_key not in keys:
                keys.append(parent_key)
    return tuple(dict.fromkeys(keys))


def _citation_object_allowed(
    item: Citation,
    src_uref: str | None,
    allowed_forwarded_refs: Mapping[str, AbstractSet[str]] | AbstractSet[str] | None,
) -> bool:
    if allowed_forwarded_refs is None:
        return True
    allowed = allowed_forwarded_refs.get(src_uref or "", frozenset()) if isinstance(allowed_forwarded_refs, Mapping) else allowed_forwarded_refs
    if any(key in allowed for key in _citation_object_lookup_keys(item)):
        return True
    if src_uref is not None:
        if item.unit_ref == src_uref:
            return True
        if (src_reg := parse_region(src_uref)) is not None and src_reg.parent_ref.startswith("_files__"):
            expected_target = (
                page_ref(src_reg.parent_ref, src_reg.page)
                if src_reg.page is not None
                else src_reg.parent_ref
            )
            if item.unit_ref == expected_target:
                return True
    rel_name, sep, _ = item.unit_ref.partition(":")
    if sep:
        parsed = parse_file_unit(rel_name, item.unit_ref)
        if parsed is not None and src_uref is not None and parsed.file_ref == src_uref:
            return True
    return False


def _validate_file_citation_location(
    core: Core,
    item: Citation,
    rec: Mapping[str, Any],
    parsed_page: int | None,
) -> None:
    if isinstance(item.location, (TextSpan, Box)) and item.location.page is not None:
        if parsed_page is not None and item.location.page != parsed_page:
            raise LaceleafError("citation_mismatch", f"location.page={item.location.page} conflicts with unit_ref page {parsed_page}")
        if rec.get("page_count") is not None and not (1 <= item.location.page <= int(rec["page_count"])):
            raise LaceleafError("citation_mismatch", f"location.page={item.location.page} exceeds page_count={rec['page_count']}")
    if isinstance(item.location, TextSpan):
        eff_p = item.location.page if item.location.page is not None else parsed_page
        if eff_p is None and rec.get("kind") != "text":
            raise LaceleafError("citation_mismatch", f"file-level text spans require kind='text' (got {rec.get('kind')!r})")
        blob_path = str(core.root / "blobs" / str(rec["blob"])) if rec.get("blob") else None
        _validate_text_span(_read_file_text(blob_path, eff_p), item.location, item.quote)


def _validate_citation_obj(
    ctx: _CiteValidationCtx,
    item: Citation,
    src_uref: str | None,
) -> tuple[str, dict[str, Any] | None]:
    if item._bucket_id != ctx.core.bucket_id:
        raise LaceleafError("citation_mismatch", f"citation {item.ref!r} does not belong to this bucket")
    if not _citation_object_allowed(item, src_uref, ctx.allowed_forwarded_refs):
        raise LaceleafError("citation_mismatch", f"citation {item.ref!r} does not belong to unit {src_uref!r} or its inputs")
    if not plugins.is_valid_location(item.location):
        raise LaceleafError("citation_mismatch", f"unsupported citation location {type(item.location).__name__}")
    if item.ref != citation_ref(item.unit_ref, item.location, quote=item.quote, label=item.label, meta=item.meta):
        raise LaceleafError("citation_mismatch", f"citation ref {item.ref!r} does not match its location/metadata")
    found = _resolve_unit_for_validation(ctx.con, ctx.tx, item.unit_ref, ctx.lookups.units_by_ref, loc=item.location)
    if found is None:
        raise LaceleafError("citation_mismatch", f"cited unit {item.unit_ref!r} is no longer live")
    desc, rec, parsed_page = found
    is_files = desc.policy == "files"
    _check_loc_unit(item.location, rec, is_files, item.unit_ref)
    if is_files:
        _validate_file_citation_location(ctx.core, item, rec, parsed_page)
        return item.ref, _citation_to_record(item)
    if isinstance(item.location, WholeUnit) and is_synthetic_unit_ref(item.ref):
        return item.ref, None
    if isinstance(item.location, TextSpan):
        if item.location.field is None or rec.get(item.location.field) is None:
            raise LaceleafError("citation_mismatch", "row TextSpan citations require a non-null field")
        _validate_text_span(format_cell(rec[item.location.field]), item.location, item.quote)
    return item.ref, _citation_to_record(item)


def _validate_cite_str(
    ctx: _CiteValidationCtx,
    item: str,
    src_uref: str | None,
) -> tuple[str, dict[str, Any] | None]:
    if not _is_valid_utf8(item):
        raise LaceleafError("citation_mismatch", "citation reference contains invalid UTF-8")
    if ctx.allowed_forwarded_refs is not None:
        allowed = ctx.allowed_forwarded_refs.get(src_uref or "", frozenset()) if isinstance(ctx.allowed_forwarded_refs, Mapping) else ctx.allowed_forwarded_refs
        if item not in allowed:
            raise LaceleafError("citation_mismatch", f"forwarded citation {item!r} not in unit {src_uref!r}'s allowed provenance")
    if item.startswith(ATTACHED_PREFIX):
        from ..sources import attach

        if not attach.is_valid_attached_cite(ctx.core, ctx.con, ctx.tx, item):
            raise LaceleafError("citation_mismatch", f"attached citation {item!r} is not carried by a pinned edition")
        return item, None
    stored_targets, carried_cache, prefetched_units = ctx.lookups
    if is_synthetic_unit_ref(item):
        if _resolve_unit_for_validation(ctx.con, ctx.tx, item[len(SYNTHETIC_UNIT_PREFIX):], prefetched_units) is None:
            raise LaceleafError("citation_mismatch", f"whole-unit citation {item!r} is not live")
        return item, None
    if item in stored_targets:
        target_u = stored_targets[item]
        is_carried = carried_cache.get(item)
        if is_carried is None:
            is_carried = _is_cite_carried(ctx.con, ctx.tx, item, target_unit_ref=target_u)
            carried_cache[item] = is_carried
        if is_carried and _resolve_unit_for_validation(ctx.con, ctx.tx, target_u, prefetched_units) is not None:
            return item, None
    if (unsaved := ctx.core._unsaved_cites.get(item)) is not None and _resolve_unit_for_validation(
        ctx.con, ctx.tx, str(unsaved["target_unit_ref"]), prefetched_units
    ) is not None:
        return item, dict(unsaved)
    raise LaceleafError("citation_mismatch", f"{item!r} is not a valid live citation in this bucket")


def _validate_one_cite(
    ctx: _CiteValidationCtx,
    item: Any,
    src_uref: str | None,
) -> tuple[str, dict[str, Any] | None]:
    if isinstance(item, Citation) and item.ref.startswith(ATTACHED_PREFIX):
        item = item.ref
    if isinstance(item, Citation):
        return _validate_citation_obj(ctx, item, src_uref)
    item = _cite_item(item)
    if isinstance(item, str):
        return _validate_cite_str(ctx, item, src_uref)
    raise LaceleafError(
        "type_mismatch", f"citation column expects Citation, str, citation dict, or None, not {type(item).__name__}"
    )


def _lookup_existing_registry_hashes(
    con: duckdb.DuckDBPyConnection,
    core: Core,
    existing: RelationDescriptor,
    cite_refs: Sequence[str],
) -> dict[str, str]:
    """Return `{cite: _laceleaf_row_hash}` for live rows in `existing` matching `cite_refs`."""
    if not existing.parts or not cite_refs:
        return {}
    paths = ", ".join(lit(core.data_dir / p) for p in existing.parts)
    raw = f"read_parquet([{paths}], union_by_name = true)"
    tmp_name = f"_laceleaf_inc_cites_{uuid.uuid4().hex}"
    con.register(tmp_name, pa.table({"cite": pa.array(list(cite_refs), type=pa.string())}))
    try:
        if len(existing.parts) == 1:
            sql = (
                f'SELECT "cite", {_ROW_HASH} FROM {raw} '
                f'WHERE NOT {_ROW_DELETED} AND "cite" IN (SELECT cite FROM {tmp_name})'
            )
        else:
            sql = (
                f'SELECT "cite", {_ROW_HASH} FROM ('
                f'SELECT "cite", {_ROW_HASH}, {_ROW_SEQ}, {_ROW_DELETED} FROM {raw} '
                f'WHERE "cite" IN (SELECT cite FROM {tmp_name}) '
                f'QUALIFY row_number() OVER (PARTITION BY "cite" ORDER BY {_ROW_SEQ} DESC) = 1'
                f") WHERE NOT {_ROW_DELETED}"
            )
        return {str(c): str(h) for c, h in con.execute(sql).fetchall()}
    finally:
        con.unregister(tmp_name)


def _lookup_existing_registry_records(
    con: duckdb.DuckDBPyConnection,
    core: Core,
    existing: RelationDescriptor,
    cite_refs: Sequence[str],
    user_cols: Sequence[str],
) -> dict[str, dict[str, Any]]:
    """Return full live registry records in `existing` matching `cite_refs`."""
    if not existing.parts or not cite_refs:
        return {}
    paths = ", ".join(lit(core.data_dir / p) for p in existing.parts)
    raw = f"read_parquet([{paths}], union_by_name = true)"
    cols_sql = ", ".join(q(c) for c in user_cols)
    tmp_name = f"_laceleaf_conf_cites_{uuid.uuid4().hex}"
    con.register(tmp_name, pa.table({"cite": pa.array(list(cite_refs), type=pa.string())}))
    try:
        if len(existing.parts) == 1:
            sql = (
                f"SELECT {cols_sql} FROM {raw} "
                f'WHERE NOT {_ROW_DELETED} AND "cite" IN (SELECT cite FROM {tmp_name})'
            )
        else:
            sql = (
                f"SELECT {cols_sql} FROM ("
                f"SELECT {cols_sql}, {_ROW_SEQ}, {_ROW_DELETED} FROM {raw} "
                f'WHERE "cite" IN (SELECT cite FROM {tmp_name}) '
                f'QUALIFY row_number() OVER (PARTITION BY "cite" ORDER BY {_ROW_SEQ} DESC) = 1'
                f") WHERE NOT {_ROW_DELETED}"
            )
        return {
            str(r["cite"]): r
            for r in arrow_to_row_list(
                con.sql(sql).to_arrow_table(),
                col_types=dict(REGISTRY_SCHEMA),
            )
        }
    finally:
        con.unregister(tmp_name)


def _upsert_registry_in_tx(core: Core, tx: Transaction, records: Sequence[Mapping[str, Any]]) -> None:
    existing = tx.relations.get(CITATION_REGISTRY_NAME)
    user_cols = [c for c, _ in REGISTRY_SCHEMA]
    non_source_cols = [c for c in user_cols if c != "source"]
    deduped = {str(r["cite"]): {c: r.get(c) for c in user_cols} for r in records}
    if existing is not None and not deduped:
        return
    new_items: list[tuple[dict[str, Any], str]] = []
    conflicts: list[tuple[str, dict[str, Any], str]] = []
    if existing is not None and existing.parts and deduped:
        with core._parquet_cursor() as check_con:
            current_hashes = _lookup_existing_registry_hashes(check_con, core, existing, list(deduped))
            for c_ref, rec in deduped.items():
                h = _row_hash(rec, user_cols)
                prev_hash = current_hashes.get(c_ref)
                if prev_hash is None:
                    new_items.append((rec, h))
                elif prev_hash != h:
                    conflicts.append((c_ref, rec, h))
            if conflicts:
                conflict_refs = [c_ref for c_ref, _, _ in conflicts]
                existing_rows = _lookup_existing_registry_records(check_con, core, existing, conflict_refs, user_cols)
                for c_ref, rec, h in conflicts:
                    prev = existing_rows.get(c_ref)
                    if prev is not None and _row_hash(prev, non_source_cols) == _row_hash(rec, non_source_cols):
                        new_items.append((rec, h))
                    else:
                        raise LaceleafError("citation_mismatch", f"citation ref {c_ref!r} conflicts with existing registry record")
    else:
        for rec in deduped.values():
            new_items.append((rec, _row_hash(rec, user_cols)))
    if existing is not None and not new_items:
        return
    part_seq = next(iter(tx.allocate_ids(f"part_seq:{CITATION_REGISTRY_NAME}", 1)))
    id_iter = iter(tx.allocate_ids(f"row:{CITATION_REGISTRY_NAME}", len(new_items)) if new_items else range(0))
    out_rows = [{"unit_ref": f"{CITATION_REGISTRY_NAME}:{next(id_iter)}.0", **rec, _ROW_HASH: h, _ROW_SEQ: part_seq, _ROW_DELETED: False} for rec, h in new_items]
    specs = [("unit_ref", "VARCHAR"), *REGISTRY_SCHEMA, (_ROW_HASH, "VARCHAR"), (_ROW_SEQ, "BIGINT"), (_ROW_DELETED, "BOOLEAN")]
    promoted = core._stage_and_promote(CITATION_REGISTRY_NAME, _rows_to_arrow(CITATION_REGISTRY_NAME, out_rows, specs))
    parts = core._append_run_part(CITATION_REGISTRY_NAME, existing.parts if existing else (), promoted, latest_by="cite")
    tx.set_relation(RelationDescriptor(name=CITATION_REGISTRY_NAME, schema=REGISTRY_SCHEMA, policy="keyed", parts=parts, keys=("cite",)))
