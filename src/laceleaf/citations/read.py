"""Citation reading, unit lookup, provenance chain resolution, and Arrow streaming."""
from __future__ import annotations

import dataclasses
import json
import weakref
from collections.abc import Callable, Iterable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from contextlib import closing, nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import duckdb
import pyarrow as pa

from ..errors import LaceleafError
from ..media import blobs
from ..media.byte_facts import file_text, page_text
from ..schema import q, row_parent
from ..storage.catalog import RelationDescriptor, Revision
from ..storage.graph import duckdb_ref, refresh_order
from ..storage.refs import CITE_REF, clip_window_count, page_ref, parse_file_unit
from ..units import (
    Box,
    Citation,
    TextSpan,
    WholeFile,
    WholeUnit,
    _own_page,
    _seed_chain_cache,
    _surface_from_chain,
    format_cell,
    plugins,
)
from .sql import (
    ATTACHED_PREFIX,
    CITATION_REGISTRY_NAME,
    PUBLIC_CITATION_COLUMNS,
    SYNTHETIC_UNIT_PREFIX,
    _is_list_type,
    _primary_cite_col,
    _schema_types,
    is_internal_name,
    is_synthetic_unit_ref,
)

if TYPE_CHECKING:
    from ..core.engine import Core


def _read_file_text(blob_path: str | None, page: int | None, *, error_code: str = "citation_mismatch") -> str:
    if blob_path and blobs.remote_missing(blob_path):
        blobs.ensure(blob_path)
    if blob_path:
        blobs.check_linked(blob_path)   # a moved or changed `copy=False` original is `gone`, whatever error_code says
    if not blob_path or not Path(blob_path).is_file():
        raise LaceleafError(error_code, "retained file blob is missing or unreadable")
    try:
        if page is not None:
            return page_text(blob_path, page)
        try:
            return file_text(blob_path)
        except UnicodeDecodeError:
            return Path(blob_path).read_bytes().decode("utf-8", errors="replace")
    except Exception as exc:
        raise LaceleafError(error_code, f"cannot read retained file text: {exc}") from None


def _files_public_view(rev: Revision, name: str, desc: RelationDescriptor) -> str | None:
    pub = str(desc.meta["public_name"]) if isinstance(desc.meta.get("public_name"), str) else (name[8:] if name.startswith("_files__") else "")
    return pub if pub in rev.relations and rev.relations[pub].policy == "view" else None


def _unit_lookup_targets(rev: Revision, unit_ref: str) -> list[str]:
    rel_name, sep, _ = unit_ref.partition(":")
    if not sep or is_internal_name(rel_name) or (desc := rev.relations.get(rel_name)) is None or desc.policy == "view":
        return []
    return [_files_public_view(rev, rel_name, desc) or rel_name] if desc.policy == "files" else [rel_name]


def _citation_read_targets(rev: Revision, *, include_views: bool = False) -> list[str]:
    with_views = include_views or "_laceleaf_attachments" in rev.relations or "_laceleaf_remote_meta" in rev.relations
    targets: list[str] = [CITATION_REGISTRY_NAME]
    for name, desc in rev.relations.items():
        if is_internal_name(name):
            continue
        if desc.policy != "view":
            targets.append(name)
            if desc.policy == "files" and (pub := _files_public_view(rev, name, desc)) is not None:
                targets.append(pub)
        elif with_views and desc.cite_columns:
            targets.append(name)
    return targets


_REG_COLS = "cite, target_unit_ref AS unit_ref, source, kind, version, location_json, quote, label, meta_json"
_PUBLIC_CITATION_COL_NAMES = tuple(c for c, _ in PUBLIC_CITATION_COLUMNS)
_FILE_UNIT_COLS: tuple[str, ...] = (
    "unit_ref",
    "file",
    "kind",
    "blob",
    "page_count",
    "duration",
    "parent",
    "first_page",
    "cite",
)


def _available_relation_columns(desc: RelationDescriptor) -> frozenset[str]:
    return frozenset({"unit_ref", *(c for c, _ in desc.schema)})


def _select_clause(desc: RelationDescriptor, columns: Iterable[str] | None) -> str:
    if columns is None:
        return "*"
    avail = _available_relation_columns(desc)
    chosen: list[str] = ["unit_ref"]
    seen: set[str] = {"unit_ref"}
    for col in columns:
        if col not in seen and col in avail:
            seen.add(col)
            chosen.append(col)
    return ", ".join(q(col) for col in chosen)


def _synthetic_unit_columns(desc: RelationDescriptor) -> tuple[str, ...]:
    if desc.policy == "files":
        return _FILE_UNIT_COLS
    parent_col = _primary_cite_col(desc)
    return ("unit_ref", parent_col) if parent_col is not None else ("unit_ref",)


def _registered_unit_columns(
    desc: RelationDescriptor,
    rec_dict: Mapping[str, Any],
) -> tuple[str, ...] | None:
    """Return minimal columns needed from `desc` to hydrate `rec_dict`, or `None` if a full row is required."""
    kind = str(rec_dict["kind"])
    spec = plugins.location_spec_for_kind(kind)
    is_files = desc.policy == "files"

    if spec is None:
        return _synthetic_unit_columns(desc)

    if spec.readable_against is not None:
        return _synthetic_unit_columns(desc) if spec.builtin else None

    if kind == "text_span" and spec.cls is TextSpan:
        if is_files:
            return _FILE_UNIT_COLS
        cols: list[str] = ["unit_ref"]
        try:
            data = json.loads(str(rec_dict["location_json"] or "{}"))
        except (TypeError, ValueError):
            data = None
        if isinstance(data, dict) and isinstance(data.get("field"), str):
            cols.append(data["field"])
        parent_col = _primary_cite_col(desc)
        if parent_col is not None:
            cols.append(parent_col)
        return tuple(cols)

    if issubclass(spec.cls, TextSpan):
        return None

    return _synthetic_unit_columns(desc)


def _accepted_file_row(unit_ref_str: str, hist: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "unit_ref": unit_ref_str,
        "file": hist.get("file"),
        "kind": hist.get("kind"),
        "blob": hist.get("blob"),
        "sha256": hist.get("sha256"),
        "page_count": hist.get("page_count"),
        "duration": hist.get("duration"),
        "width": hist.get("width"),
        "height": hist.get("height"),
        "parent": hist.get("parent"),
        "first_page": hist.get("first_page"),
        "cite": hist.get("cite"),
    }


def _collect_accepted_by_collection(
    rev: Revision,
    wanted_refs: AbstractSet[str] | None,
) -> dict[str, list[tuple[str, str, Mapping[str, Any]]]]:
    by_col: dict[str, list[tuple[str, str, Mapping[str, Any]]]] = {}
    for desc in rev.relations.values():
        raw = desc.meta.get("accepted_sources")
        if not isinstance(raw, Mapping) or not raw:
            continue
        for old_file_ref, rec in raw.items():
            old_ref_str = str(old_file_ref)
            if (wanted_refs is not None and old_ref_str not in wanted_refs) or not isinstance(rec, Mapping):
                continue
            col = rec.get("collection")
            acc_as = rec.get("accepted_as")
            if isinstance(col, str) and isinstance(acc_as, str) and col and acc_as:
                by_col.setdefault(col, []).append((old_ref_str, acc_as, rec))
    return by_col


def _accepted_source_records(
    con: duckdb.DuckDBPyConnection,
    rev: Revision,
    *,
    wanted_refs: AbstractSet[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Return `{old_file_ref: record}` for accepted historical file units whose `accepted_as` is still live."""
    if not any(d.meta.get("accepted_sources") for d in rev.relations.values()):
        return {}
    by_col = _collect_accepted_by_collection(rev, wanted_refs)
    if not by_col:
        return {}
    out: dict[str, dict[str, Any]] = {}
    for col, items in by_col.items():
        col_desc = rev.relations.get(col)
        if col_desc is None or col_desc.policy != "files":
            continue
        acc_refs = list(dict.fromkeys(acc_as for _, acc_as, _ in items))
        rows = con.execute(
            f"SELECT unit_ref FROM {duckdb_ref(col, col_desc)} WHERE unit_ref IN (SELECT unnest(?::VARCHAR[]))",
            [acc_refs],
        ).fetchall()
        live_set = {str(r[0]) for r in rows if r[0] is not None}
        for old_file_ref, acc_as, acc_rec in items:
            if acc_as in live_set and old_file_ref not in out:
                out[old_file_ref] = dict(acc_rec)
    return out


def _file_unit_in_bounds(parsed: Any, rec: Mapping[str, Any], *, require_page_count: bool) -> bool:
    if parsed.page is not None:
        pc = rec.get("page_count")
        if pc is None:
            if require_page_count:
                return False
        elif not (1 <= parsed.page <= int(pc)):
            return False
    if parsed.clip is not None:
        return 0 <= parsed.clip < clip_window_count(rec.get("duration"), parsed.step_us)
    return True


def _lookup_file_unit(
    con: duckdb.DuckDBPyConnection,
    rev: Revision,
    rel_name: str,
    desc: RelationDescriptor,
    unit_ref: str,
    *,
    columns: Iterable[str] | None = None,
) -> tuple[RelationDescriptor, dict[str, Any], int | None] | None:
    parsed = parse_file_unit(rel_name, unit_ref)
    if parsed is None:
        return None
    qrel = _files_public_view(rev, rel_name, desc) or rel_name
    qdesc = rev.relations.get(qrel) or desc
    sel = _select_clause(qdesc, columns)
    cur = con.execute(
        f"SELECT {sel} FROM {duckdb_ref(qrel, rev.relations.get(qrel))} WHERE unit_ref = ? LIMIT 1",
        [parsed.file_ref],
    )
    row = cur.fetchone()
    if row is not None:
        rec = dict(zip([d[0] for d in cur.description], row, strict=True))
        return (desc, rec, parsed.page) if _file_unit_in_bounds(parsed, rec, require_page_count=True) else None
    hist = _accepted_source_records(con, rev, wanted_refs=frozenset((parsed.file_ref,))).get(parsed.file_ref)
    if hist is None:
        return None
    rec = _accepted_file_row(parsed.file_ref, hist)
    return (desc, rec, parsed.page) if _file_unit_in_bounds(parsed, rec, require_page_count=False) else None


def _lookup_unit(
    con: duckdb.DuckDBPyConnection,
    rev: Revision,
    unit_ref: str,
    *,
    columns: Iterable[str] | None = None,
) -> tuple[RelationDescriptor, dict[str, Any], int | None] | None:
    rel_name, sep, _ = unit_ref.partition(":")
    if not sep or is_internal_name(rel_name):
        return None
    desc = rev.relations.get(rel_name)
    if desc is None or desc.policy == "view":
        return None
    if desc.policy == "files":
        return _lookup_file_unit(con, rev, rel_name, desc, unit_ref, columns=columns)
    sel = _select_clause(desc, columns)
    cur = con.execute(f"SELECT {sel} FROM {duckdb_ref(rel_name, desc)} WHERE unit_ref = ? LIMIT 1", [unit_ref])
    row = cur.fetchone()
    return None if row is None else (desc, dict(zip([d[0] for d in cur.description], row, strict=True)), None)


def _fetch_relation_rows_by_unit_ref(
    con: duckdb.DuckDBPyConnection,
    rel_sql: str,
    desc: RelationDescriptor,
    unit_refs: Sequence[str],
    *,
    columns: Iterable[str] | None,
) -> dict[str, dict[str, Any]]:
    if not unit_refs:
        return {}
    sel = _select_clause(desc, columns)
    cur = con.execute(
        f"SELECT {sel} FROM {rel_sql} WHERE unit_ref IN (SELECT unnest(?::VARCHAR[]))",
        [list(unit_refs)],
    )
    cols = [d[0] for d in cur.description]
    by_ref: dict[str, dict[str, Any]] = {}
    for row in cur.fetchall():
        rec = dict(zip(cols, row, strict=True))
        uref = str(rec["unit_ref"])
        if uref not in by_ref:
            by_ref[uref] = rec
    return by_ref


def _lookup_file_units_many(
    con: duckdb.DuckDBPyConnection,
    rev: Revision,
    rel_name: str,
    items: Sequence[tuple[str, Any]],
    *,
    columns: Iterable[str] | None,
) -> dict[str, tuple[RelationDescriptor, dict[str, Any], int | None]]:
    desc = rev.relations[rel_name]
    qrel = _files_public_view(rev, rel_name, desc) or rel_name
    qdesc = rev.relations.get(qrel) or desc
    unique_file_refs = list(dict.fromkeys(parsed.file_ref for _, parsed in items))
    recs_by_file_ref = _fetch_relation_rows_by_unit_ref(
        con, duckdb_ref(qrel, rev.relations.get(qrel)), qdesc, unique_file_refs, columns=columns
    )
    missing_refs = {parsed.file_ref for _, parsed in items if parsed.file_ref not in recs_by_file_ref}
    accepted = _accepted_source_records(con, rev, wanted_refs=missing_refs) if missing_refs else {}
    out: dict[str, tuple[RelationDescriptor, dict[str, Any], int | None]] = {}
    for uref, parsed in items:
        file_rec = recs_by_file_ref.get(parsed.file_ref)
        if file_rec is not None:
            if _file_unit_in_bounds(parsed, file_rec, require_page_count=True):
                out[uref] = (desc, file_rec, parsed.page)
            continue
        hist = accepted.get(parsed.file_ref)
        if hist is None:
            continue
        acc_rec = _accepted_file_row(parsed.file_ref, hist)
        if _file_unit_in_bounds(parsed, acc_rec, require_page_count=False):
            out[uref] = (desc, acc_rec, parsed.page)
    return out


def _lookup_units_many(
    con: duckdb.DuckDBPyConnection,
    rev: Revision,
    cols_by_unit_ref: Mapping[str, tuple[str, ...]],
) -> dict[str, tuple[RelationDescriptor, dict[str, Any], int | None]]:
    """Batch-resolve projected live unit rows grouped by `(relation_name, cols_tuple)`."""
    if not cols_by_unit_ref:
        return {}
    file_groups: dict[tuple[str, tuple[str, ...]], list[tuple[str, Any]]] = {}
    table_groups: dict[tuple[str, tuple[str, ...]], list[str]] = {}
    for uref, cols in cols_by_unit_ref.items():
        rel_name, sep, _ = uref.partition(":")
        if not sep or is_internal_name(rel_name):
            continue
        desc = rev.relations.get(rel_name)
        if desc is None or desc.policy == "view":
            continue
        key = (rel_name, cols)
        if desc.policy == "files":
            parsed = parse_file_unit(rel_name, uref)
            if parsed is not None:
                file_groups.setdefault(key, []).append((uref, parsed))
        else:
            table_groups.setdefault(key, []).append(uref)

    out: dict[str, tuple[RelationDescriptor, dict[str, Any], int | None]] = {}
    for (rel_name, cols), items in file_groups.items():
        out.update(_lookup_file_units_many(con, rev, rel_name, items, columns=cols))
    for (rel_name, cols), rel_unit_refs in table_groups.items():
        desc = rev.relations[rel_name]
        recs = _fetch_relation_rows_by_unit_ref(con, duckdb_ref(rel_name, desc), desc, rel_unit_refs, columns=cols)
        for uref, rec in recs.items():
            out[uref] = (desc, rec, None)
    return out


def _lookup_registry_many(
    con: duckdb.DuckDBPyConnection,
    refs: Sequence[str],
) -> dict[str, dict[str, Any]]:
    """Fetch all requested citation registry rows in a single DuckDB query."""
    if not refs:
        return {}
    rows = con.execute(
        f"SELECT {_REG_COLS} FROM main.{q(CITATION_REGISTRY_NAME)} WHERE cite IN (SELECT unnest(?::VARCHAR[]))",
        [list(refs)],
    ).fetchall()
    out: dict[str, dict[str, Any]] = {}
    for row in rows:
        cite = str(row[0])
        if cite not in out:
            out[cite] = dict(zip(_PUBLIC_CITATION_COL_NAMES, row, strict=True))
    return out


def _prioritized_citing_relations(rev: Revision, target_unit_refs: Iterable[str]) -> list[RelationDescriptor]:
    """Return live citing relations ordered with `cited_relations` and dependency matches first."""
    citing = [
        d for n, d in sorted(rev.relations.items())
        if not is_internal_name(n) and d.policy != "view" and d.cite_columns
    ]
    if len(citing) <= 1:
        return citing
    target_names: set[str] = set()
    for target_unit_ref in target_unit_refs:
        target_rel = target_unit_ref.partition(":")[0]
        if not target_rel:
            continue
        target_names.add(target_rel)
        target_desc = rev.relations.get(target_rel)
        if target_desc is not None:
            if (pub := _files_public_view(rev, target_rel, target_desc)) is not None:
                target_names.add(pub)
            elif isinstance(target_desc.meta.get("public_name"), str):
                target_names.add(str(target_desc.meta["public_name"]))
    if not target_names:
        return citing

    def _priority(d: RelationDescriptor) -> tuple[bool, bool]:
        cited = d.meta.get("cited_relations")
        has_cited = isinstance(cited, list) and any(isinstance(x, str) and x in target_names for x in cited)
        has_dep = bool(target_names.intersection(d.dependencies))
        return (not has_cited, not has_dep)

    return sorted(citing, key=_priority)


def _find_carried_cites(
    con: duckdb.DuckDBPyConnection,
    rev: Revision,
    ref_to_target: Mapping[str, str],
) -> set[str]:
    """Return the subset of `ref_to_target` keys carried by any live citing relation in `rev`."""
    if not ref_to_target:
        return set()
    ordered = _prioritized_citing_relations(rev, ref_to_target.values())
    if not ordered:
        return set()
    remaining = set(ref_to_target.keys())
    carried: set[str] = set()
    for d in ordered:
        if not remaining:
            break
        tmap = _schema_types(d)
        rel_ref = duckdb_ref(d.name, d)
        if len(d.cite_columns) == 1 and not _is_list_type(tmap.get(d.cite_columns[0])):
            col_q = q(d.cite_columns[0])
            sql = f"SELECT DISTINCT {col_q} FROM {rel_ref} WHERE {col_q} IN (SELECT unnest(?::VARCHAR[]))"
        else:
            branches = [
                f"SELECT unnest({q(col)}) AS _cite FROM {rel_ref} WHERE {q(col)} IS NOT NULL"
                if _is_list_type(tmap.get(col))
                else f"SELECT {q(col)} AS _cite FROM {rel_ref} WHERE {q(col)} IS NOT NULL"
                for col in d.cite_columns
            ]
            sql = (
                f"WITH _wanted(_cite) AS (SELECT unnest(?::VARCHAR[])) "
                f"SELECT DISTINCT _u._cite FROM ({' UNION ALL '.join(branches)}) _u "
                f"WHERE _u._cite IN (SELECT _cite FROM _wanted)"
            )
        for (cite_val,) in con.execute(sql, [list(remaining)]).fetchall():
            c_str = str(cite_val)
            if c_str in remaining:
                carried.add(c_str)
                remaining.discard(c_str)
    return carried


def _is_cite_carried(con: duckdb.DuckDBPyConnection, rev: Revision, ref_str: str, *, target_unit_ref: str) -> bool:
    """Return True if any live citing relation in `rev` carries `ref_str`."""
    for d in _prioritized_citing_relations(rev, (target_unit_ref,)):
        tmap = _schema_types(d)
        preds: list[str] = []
        params: list[str] = []
        for col in d.cite_columns:
            if _is_list_type(tmap.get(col)):
                preds.append(f"list_contains({q(col)}, ?)")
            else:
                preds.append(f"{q(col)} = ?")
            params.append(ref_str)
        if con.execute(
            f"SELECT 1 FROM {duckdb_ref(d.name, d)} WHERE {' OR '.join(preds)} LIMIT 1",
            params,
        ).fetchone() is not None:
            return True
    return False


def row_lines(core: Core, unit_ref: str) -> list[tuple[str, tuple[float, float, float, float]]] | None:
    """The current row's `lines` column as `(text, normalized box)` pairs, or None if absent/invalid."""
    with core._read_rev() as rev, core._read_cursor(rev, targets=_unit_lookup_targets(rev, unit_ref)) as con:
        found = _lookup_unit(con, rev, unit_ref, columns=("unit_ref", "lines"))
    raw = found[1].get("lines") if found is not None else None
    if not isinstance(raw, list):
        return None
    out: list[tuple[str, tuple[float, float, float, float]]] = []
    for item in raw:
        if not isinstance(item, Mapping) or not isinstance(item.get("text"), str):
            return None
        coords = [v for k in ("x0", "y0", "x1", "y1") if isinstance(v := item.get(k), float)]
        if len(coords) != 4 or not (0.0 <= coords[0] < coords[2] <= 1.0 and 0.0 <= coords[1] < coords[3] <= 1.0):
            return None
        out.append((item["text"], (coords[0], coords[1], coords[2], coords[3])))
    return out


def _row_parent_cite(desc: RelationDescriptor, rec: Mapping[str, Any]) -> str | None:
    return row_parent(desc.cite_columns, rec)


def _span_in_bounds(loc: TextSpan, text: str) -> bool:
    if loc.spans is None and loc.start == 0 and loc.end == 0 and text == "":
        return True
    return all(0 <= s < e <= len(text) for s, e in loc.ranges)


def _file_parent_cite(rec: Mapping[str, Any], own_page: int | None) -> str | None:
    if rec.get("parent") is not None and rec.get("first_page") is not None and own_page is not None:
        return f"{SYNTHETIC_UNIT_PREFIX}{page_ref(str(rec['parent']), int(rec['first_page']) + own_page - 1)}"
    if rec.get("cite") is not None:
        return str(rec["cite"])
    return None


def _build_synthetic_citation(
    core: Core,
    rev: Revision,
    ref_str: str,
    found: tuple[RelationDescriptor, dict[str, Any], int | None] | None,
    bucket_ref: Any,
) -> tuple[Citation, bool]:
    target = ref_str[len(SYNTHETIC_UNIT_PREFIX):]
    rel_name, sep, _ = target.partition(":")
    if not sep:
        raise LaceleafError("unknown_ref", f"{ref_str!r} is not a valid citation")
    if found is None:
        raise LaceleafError("unknown_ref" if rel_name not in rev.relations else "gone", f"{ref_str!r} cannot be read")
    desc, rec, parsed_page = found
    if desc.policy == "files":
        found_in = str(rec.get("file") or desc.name)
        blob_path = str(core.root / "blobs" / str(rec["blob"])) if rec.get("blob") else None
        parent = _file_parent_cite(rec, parsed_page)
        parent_verified = bool(parent is not None and "cite" in desc.cite_columns)
        if parsed_page is not None and not (blob_path and blobs.remote_missing(blob_path)):
            txt = _read_file_text(blob_path, parsed_page, error_code="gone")
            return Citation(
                ref_str, target, found_in,
                TextSpan(0, len(txt), page=parsed_page),
                quote=txt, _text=txt, _path=blob_path, parent=parent,
                _bucket=bucket_ref, _page=parsed_page, _file=found_in,
            ), parent_verified
        text_loader = (
            (lambda p=blob_path, n=parsed_page: page_text(p, n))
            if (blob_path and parsed_page is not None)
            else None
        )
        return Citation(
            ref_str, target, found_in, WholeFile(),
            _text=text_loader, _path=blob_path, parent=parent,
            _bucket=bucket_ref, _page=parsed_page, _file=found_in,
        ), parent_verified
    parent = _row_parent_cite(desc, rec)
    return Citation(ref_str, target, desc.name, WholeUnit(), parent=parent, _bucket=bucket_ref), parent is not None


def _build_registered_citation(
    core: Core,
    ref_str: str,
    rec_dict: Mapping[str, Any],
    found: tuple[RelationDescriptor, dict[str, Any], int | None],
    bucket_ref: Any,
) -> tuple[Citation, bool]:
    desc, unit_rec, parsed_page = found
    is_files = desc.policy == "files"
    kind = str(rec_dict["kind"])
    stored_version = int(rec_dict.get("version") or 1)
    stored_location_json = str(rec_dict["location_json"] or "{}")
    loc, status = plugins.deserialize_location(
        kind,
        stored_version,
        stored_location_json,
        unit=unit_rec,
        is_files=is_files,
    )
    spec = plugins.location_spec_for_kind(kind)
    if loc is None:
        if spec is not None and not spec.builtin:
            if status == "bounds_failed":
                raise LaceleafError(
                    "citation_mismatch",
                    f"{ref_str!r} location failed bounds check against current source",
                )
            raise LaceleafError(
                "citation_mismatch",
                f"{ref_str!r} location payload is invalid for plugin {kind!r}",
            )
        raise LaceleafError("gone", f"{ref_str!r} location is no longer valid")
    stored_location = (
        (kind, stored_version, plugins.canonical_json(json.loads(stored_location_json), f"{kind} location"))
        if status == "registered" and spec is not None and not spec.builtin and stored_version != spec.version
        else None
    )
    blob_path = str(core.root / "blobs" / str(unit_rec["blob"])) if is_files and unit_rec.get("blob") else None
    text_val: str | Callable[[], str] | None = None
    if isinstance(loc, TextSpan):
        eff_page = loc.page or parsed_page
        if (
            is_files
            and blob_path is not None
            and rec_dict.get("quote") is not None
            and ((eff_page is not None and blobs.remote_missing(blob_path)) or blobs.linked_and_unavailable(blob_path))
        ):
            # Not fetched yet, or a `copy=False` original that has moved or changed: the recorded quote, file and page
            # still read, and only asking for the text around it reaches for the bytes.
            def _load_text(p: str = blob_path, n: int | None = eff_page) -> str:
                return _read_file_text(p, n, error_code="gone")

            text_val = _load_text
        else:
            text_val = (
                _read_file_text(blob_path, eff_page, error_code="gone")
                if is_files
                else (format_cell(unit_rec[loc.field]) if loc.field is not None and unit_rec.get(loc.field) is not None else None)
            )
            if text_val is None or not _span_in_bounds(loc, text_val) or loc.quote_of(text_val) != rec_dict["quote"]:
                raise LaceleafError("gone", f"{ref_str!r} quote no longer matches current source text")
    meta_obj = json.loads(str(rec_dict["meta_json"])) if rec_dict.get("meta_json") is not None else None
    own_page = loc.page if isinstance(loc, (TextSpan, Box)) and loc.page is not None else parsed_page
    parent = _file_parent_cite(unit_rec, own_page) if is_files else _row_parent_cite(desc, unit_rec)
    parent_verified = parent is not None and (not is_files or "cite" in desc.cite_columns)
    source = str(rec_dict["source"])
    return Citation(
        ref_str, str(rec_dict["unit_ref"]), source, loc,
        quote=rec_dict.get("quote"), _text=text_val, _path=blob_path,
        parent=parent,
        label=rec_dict.get("label"), meta=meta_obj,
        _bucket=bucket_ref, _page=own_page, _file=source if is_files else None,
        _stored_location=stored_location,
    ), parent_verified


def _uncarried(ref_str: str) -> LaceleafError:
    return LaceleafError(
        "gone",
        f"{ref_str!r} can no longer be read: no citation column holds it. A ref kept in a plain column or outside the "
        f"bucket reads only in the session that minted it; save the Citation object itself in a table, e.g. "
        f"b.add_table(name, [{{'id': 1, 'cite': c}}], key='id'), and cite again if the source changed.",
    )


def _read_in_con_checked(
    core: Core,
    con: duckdb.DuckDBPyConnection,
    rev: Revision,
    ref_str: str,
    *,
    _verified_carried: bool = False,
) -> tuple[Citation, bool]:
    bucket_ref: Any = weakref.ref(core)
    if ref_str.startswith(ATTACHED_PREFIX):
        from ..sources import attach

        return attach.read_attached(core, ref_str, con=con, rev=rev), False

    if is_synthetic_unit_ref(ref_str):
        target = ref_str[len(SYNTHETIC_UNIT_PREFIX):]
        rel_name, sep, _ = target.partition(":")
        if not sep:
            raise LaceleafError("unknown_ref", f"{ref_str!r} is not a valid citation")
        desc_pre = rev.relations.get(rel_name) if not is_internal_name(rel_name) else None
        cols = _synthetic_unit_columns(desc_pre) if desc_pre is not None and desc_pre.policy != "view" else None
        found = _lookup_unit(con, rev, target, columns=cols)
        return _build_synthetic_citation(core, rev, ref_str, found, bucket_ref)

    row = con.execute(
        f"SELECT {_REG_COLS} FROM main.{q(CITATION_REGISTRY_NAME)} WHERE cite = ? LIMIT 1",
        [ref_str],
    ).fetchone()
    if row is not None:
        rec_dict = dict(zip(_PUBLIC_CITATION_COL_NAMES, row, strict=True))
        if (
            not _verified_carried
            and ref_str not in core._unsaved_cites
            and not _is_cite_carried(con, rev, ref_str, target_unit_ref=str(rec_dict["unit_ref"]))
        ):
            raise _uncarried(ref_str)
    elif (unsaved := core._unsaved_cites.get(ref_str)) is not None:
        rec_dict = {**unsaved, "unit_ref": unsaved["target_unit_ref"]}
    else:
        if not CITE_REF.match(ref_str):
            raise LaceleafError("unknown_ref", f"{ref_str!r} is not a citation in this bucket")
        raise _uncarried(ref_str)

    target_uref = str(rec_dict["unit_ref"])
    rel_name, sep, _ = target_uref.partition(":")
    desc_pre = rev.relations.get(rel_name) if sep and not is_internal_name(rel_name) else None
    cols = _registered_unit_columns(desc_pre, rec_dict) if desc_pre is not None and desc_pre.policy != "view" else None
    found = _lookup_unit(con, rev, target_uref, columns=cols)
    if found is None:
        raise LaceleafError("gone", f"{ref_str!r} target unit is no longer live")
    return _build_registered_citation(core, ref_str, rec_dict, found, bucket_ref)


def _plan_unit_request(
    core: Core,
    rev: Revision,
    ref_str: str,
    *,
    verified: bool,
    reg_rows: Mapping[str, dict[str, Any]],
    carried_refs: set[str],
) -> tuple[str, tuple[str, ...] | None] | None:
    if ref_str.startswith(ATTACHED_PREFIX):
        return None
    rec_dict: Mapping[str, Any] | None = None
    if is_synthetic_unit_ref(ref_str):
        target = ref_str[len(SYNTHETIC_UNIT_PREFIX):]
    else:
        reg_row = reg_rows.get(ref_str)
        if reg_row is not None:
            if not verified and ref_str not in core._unsaved_cites and ref_str not in carried_refs:
                return None
            rec_dict = reg_row
            target = str(reg_row["unit_ref"])
        elif (unsaved := core._unsaved_cites.get(ref_str)) is not None:
            rec_dict = unsaved
            target = str(rec_dict["target_unit_ref"])
        else:
            return None

    rel_name, sep, _ = target.partition(":")
    desc = rev.relations.get(rel_name) if sep and not is_internal_name(rel_name) else None
    if desc is None or desc.policy == "view":
        return None
    cols = _synthetic_unit_columns(desc) if rec_dict is None else _registered_unit_columns(desc, rec_dict)
    return target, cols


class _BatchLookups(NamedTuple):
    reg_rows: dict[str, dict[str, Any]]
    carried_refs: set[str]
    units_by_ref: dict[str, tuple[RelationDescriptor, dict[str, Any], int | None]]
    full_row_indices: set[int]


def _prefetch_batch_lookups(
    core: Core,
    con: duckdb.DuckDBPyConnection,
    rev: Revision,
    items: Sequence[tuple[str, bool]],
) -> _BatchLookups:
    reg_refs = [
        ref_str
        for ref_str, _ in items
        if not ref_str.startswith(ATTACHED_PREFIX) and not is_synthetic_unit_ref(ref_str)
    ]
    reg_rows = _lookup_registry_many(con, reg_refs)
    need_carried = {
        ref_str: str(reg_rows[ref_str]["unit_ref"])
        for ref_str, verified in items
        if not verified and ref_str not in core._unsaved_cites and ref_str in reg_rows
    }
    carried_refs = _find_carried_cites(con, rev, need_carried) if need_carried else set()

    cols_sets_by_ref: dict[str, set[str]] = {}
    full_row_indices: set[int] = set()
    for idx, (ref_str, verified) in enumerate(items):
        planned = _plan_unit_request(
            core, rev, ref_str, verified=verified, reg_rows=reg_rows, carried_refs=carried_refs
        )
        if planned is None:
            continue
        target, cols = planned
        if cols is None:
            full_row_indices.add(idx)
        else:
            cols_sets_by_ref.setdefault(target, set()).update(cols)

    cols_by_unit_ref = {uref: tuple(sorted(cols)) for uref, cols in cols_sets_by_ref.items()}
    units_by_ref = _lookup_units_many(con, rev, cols_by_unit_ref)
    return _BatchLookups(reg_rows, carried_refs, units_by_ref, full_row_indices)


def _resolve_prefetched_node(
    core: Core,
    con: duckdb.DuckDBPyConnection,
    rev: Revision,
    ref_str: str,
    *,
    verified: bool,
    needs_full_row: bool,
    lookups: _BatchLookups,
    bucket_ref: Any,
) -> tuple[Citation, bool]:
    if ref_str.startswith(ATTACHED_PREFIX):
        from ..sources import attach

        return attach.read_attached(core, ref_str, con=con, rev=rev), False
    if is_synthetic_unit_ref(ref_str):
        target = ref_str[len(SYNTHETIC_UNIT_PREFIX):]
        if ":" not in target:
            raise LaceleafError("unknown_ref", f"{ref_str!r} is not a valid citation")
        found = lookups.units_by_ref.get(target)
        return _build_synthetic_citation(core, rev, ref_str, found, bucket_ref)
    rec_dict = lookups.reg_rows.get(ref_str)
    if rec_dict is not None:
        if not verified and ref_str not in core._unsaved_cites and ref_str not in lookups.carried_refs:
            raise _uncarried(ref_str)
    elif (unsaved := core._unsaved_cites.get(ref_str)) is not None:
        rec_dict = {**unsaved, "unit_ref": unsaved["target_unit_ref"]}
    else:
        if not CITE_REF.match(ref_str):
            raise LaceleafError("unknown_ref", f"{ref_str!r} is not a citation in this bucket")
        raise _uncarried(ref_str)
    target_uref = str(rec_dict["unit_ref"])
    found = _lookup_unit(con, rev, target_uref) if needs_full_row else lookups.units_by_ref.get(target_uref)
    if found is None:
        raise LaceleafError("gone", f"{ref_str!r} target unit is no longer live")
    return _build_registered_citation(core, ref_str, rec_dict, found, bucket_ref)


def _read_nodes_many(
    core: Core,
    con: duckdb.DuckDBPyConnection,
    rev: Revision,
    items: Sequence[tuple[str, bool]],
    *,
    ignore_errors: bool = False,
    allow_attached_views: bool = False,
) -> tuple[dict[str, tuple[Citation, bool]], dict[str, Citation]]:
    """Batch-resolve `(ref_str, verified_carried)` pairs using set-based registry, carried, and unit lookups."""
    if not items:
        return {}, {}
    bucket_ref: Any = weakref.ref(core)
    lookups = _prefetch_batch_lookups(core, con, rev, items)

    results: dict[str, tuple[Citation, bool]] = {}
    fallback_attached: dict[str, Citation] = {}
    for idx, (ref_str, verified) in enumerate(items):
        try:
            results[ref_str] = _resolve_prefetched_node(
                core,
                con,
                rev,
                ref_str,
                verified=verified,
                needs_full_row=idx in lookups.full_row_indices,
                lookups=lookups,
                bucket_ref=bucket_ref,
            )
        except LaceleafError as exc:
            if (
                allow_attached_views
                and exc.code == "gone"
                and ref_str.startswith(ATTACHED_PREFIX)
            ):
                from ..sources import attach

                if attach.is_valid_attached_cite(core, con, rev, ref_str):
                    got = attach._read(core, [ref_str], rev=rev, owner=core).get(ref_str)
                    if got is not None:
                        fallback_attached[ref_str] = got
                        continue
            if ignore_errors:
                continue
            raise
    return results, fallback_attached


def _surface_own_page(cite: Citation) -> int | None:
    own = _own_page(cite)
    return own if own is not None else cite._page


def _surface_own_file(cite: Citation) -> str | None:
    return cite._own_file()


def _lookup_chain_node(
    core: Core,
    con: duckdb.DuckDBPyConnection,
    rev: Revision,
    next_ref: str,
    next_verified: bool,
    node_cache: dict[str, tuple[Citation, bool] | None] | None,
) -> tuple[Citation, bool] | None:
    if node_cache is not None and next_ref in node_cache:
        return node_cache[next_ref]
    try:
        found = _read_in_con_checked(core, con, rev, next_ref, _verified_carried=next_verified)
    except LaceleafError:
        if node_cache is not None:
            node_cache[next_ref] = None
        return None
    if node_cache is not None:
        node_cache[next_ref] = found
    return found


def _expand_attached_chain(p: Citation) -> list[Citation]:
    attached_nodes = [p]
    attached_seen: set[tuple[tuple[str, int] | None, str]] = {(p._bucket_id, p.ref)}
    _, _, inner_ref = p.ref[len(ATTACHED_PREFIX) :].partition("/")
    if inner_ref:
        attached_seen.add((p._bucket_id, inner_ref))
    try:
        tail = p.chain()[1:]
    except LaceleafError:
        tail = ()
    for anc in tail:
        key = (anc._bucket_id, anc.ref)
        if key in attached_seen:
            break
        attached_seen.add(key)
        attached_nodes.append(anc)
    return attached_nodes


def _attached_surface(attached_nodes: Sequence[Citation]) -> tuple[int | None, str | None]:
    if not attached_nodes:
        return None, None
    cur_page = _surface_own_page(attached_nodes[0])
    if cur_page is None and len(attached_nodes) > 1:
        surface = _surface_from_chain(attached_nodes)
        if surface is not None:
            cur_page = _own_page(surface)
    cur_file = _surface_own_file(attached_nodes[0])
    if cur_file is None and len(attached_nodes) > 1:
        cur_file = next(
            (f for c in attached_nodes if (f := _surface_own_file(c)) is not None),
            None,
        )
    return cur_page, cur_file


def _propagate_chain_surface(
    parents: Sequence[Citation],
    attached_nodes: Sequence[Citation],
    complete: bool,
) -> tuple[list[Citation], int | None, str | None]:
    cur_page, cur_file = _attached_surface(attached_nodes)
    filled_rev: list[Citation] = []
    for i in range(len(parents) - 1, -1, -1):
        p = parents[i]
        if p._path is not None or (not attached_nodes and i == len(parents) - 1 and not complete):
            cur_page = _surface_own_page(p)
            cur_file = _surface_own_file(p)
        elif p._file is not None:
            cur_file = p._file
        filled_rev.append(
            p if (p._page == cur_page and p._file == cur_file) else dataclasses.replace(p, _page=cur_page, _file=cur_file)
        )
    filled_rev.reverse()
    return [*filled_rev, *attached_nodes], cur_page, cur_file


def _resolve_chain(
    core: Core,
    con: duckdb.DuckDBPyConnection,
    rev: Revision,
    start: Citation,
    *,
    _start_parent_verified: bool = False,
    _node_cache: dict[str, tuple[Citation, bool] | None] | None = None,
) -> tuple[list[Citation], int | None, str | None, bool]:
    if start.parent is None or start.parent == start.ref:
        return [], _surface_own_page(start), _surface_own_file(start), True
    seen, parents, next_ref, complete = {start.ref}, [], start.parent, True
    attached_nodes: list[Citation] = []
    next_verified = _start_parent_verified
    while next_ref is not None:
        if next_ref in seen:
            complete = False
            break
        seen.add(next_ref)
        found = _lookup_chain_node(core, con, rev, next_ref, next_verified, _node_cache)
        if found is None:
            complete = False
            break
        p, next_verified = found
        if p.ref.startswith(ATTACHED_PREFIX):
            attached_nodes = _expand_attached_chain(p)
            complete = False
            break
        parents.append(p)
        next_ref = p.parent
    all_parents, cur_page, cur_file = _propagate_chain_surface(parents, attached_nodes, complete)
    page = _surface_own_page(start) if start._path is not None else (cur_page if all_parents else _surface_own_page(start))
    file = _surface_own_file(start) if start._path is not None else (cur_file if all_parents else _surface_own_file(start))
    return all_parents, page, file, complete


def clone_citation(citation: Citation) -> Citation:
    """Return `citation` directly (Citation and its nested `meta` are immutable)."""
    return citation


def _attach_chain_and_page(
    core: Core,
    con: duckdb.DuckDBPyConnection,
    rev: Revision,
    citation: Citation,
    *,
    _start_parent_verified: bool = False,
    _node_cache: dict[str, tuple[Citation, bool] | None] | None = None,
) -> Citation:
    if citation.ref.startswith(ATTACHED_PREFIX) or citation.parent is None or citation.parent == citation.ref:
        return citation
    parents, page, file, complete = _resolve_chain(
        core, con, rev, citation,
        _start_parent_verified=_start_parent_verified,
        _node_cache=_node_cache,
    )
    result = dataclasses.replace(citation, _page=page, _file=file)
    if complete:
        _seed_chain_cache(result, tuple(parents), (id(core), 0, rev.revision))
    return result


def _read_many_in_con(
    core: Core,
    con: duckdb.DuckDBPyConnection,
    rev: Revision,
    refs: Sequence[str],
    *,
    ignore_errors: bool = False,
    allow_attached_views: bool = False,
) -> dict[str, Citation]:
    unique_refs = list(dict.fromkeys(refs))
    if not unique_refs:
        return {}
    top_nodes, fallback_attached = _read_nodes_many(
        core,
        con,
        rev,
        [(r, False) for r in unique_refs],
        ignore_errors=ignore_errors,
        allow_attached_views=allow_attached_views,
    )
    node_cache: dict[str, tuple[Citation, bool] | None] = dict(top_nodes)
    frontier: dict[str, bool] = {}
    for cite_obj, parent_verified in top_nodes.values():
        if (
            not cite_obj.ref.startswith(ATTACHED_PREFIX)
            and cite_obj.parent is not None
            and cite_obj.parent != cite_obj.ref
            and cite_obj.parent not in node_cache
        ):
            frontier[cite_obj.parent] = frontier.get(cite_obj.parent, False) or parent_verified
    attempted: set[str] = set(node_cache.keys())
    while frontier:
        wave_items = [(r, v) for r, v in frontier.items() if r not in attempted]
        if not wave_items:
            break
        attempted.update(r for r, _ in wave_items)
        loaded, _ = _read_nodes_many(
            core,
            con,
            rev,
            wave_items,
            ignore_errors=True,
            allow_attached_views=False,
        )
        for r, _ in wave_items:
            node_cache[r] = loaded.get(r)
        next_frontier: dict[str, bool] = {}
        for p_cite, p_verified in loaded.values():
            if (
                not p_cite.ref.startswith(ATTACHED_PREFIX)
                and p_cite.parent is not None
                and p_cite.parent != p_cite.ref
                and p_cite.parent not in attempted
            ):
                next_frontier[p_cite.parent] = next_frontier.get(p_cite.parent, False) or p_verified
        frontier = next_frontier

    resolved: dict[str, Citation] = {}
    for ref_str in unique_refs:
        if ref_str in top_nodes:
            cite_obj, parent_verified = top_nodes[ref_str]
            resolved[ref_str] = _attach_chain_and_page(
                core,
                con,
                rev,
                cite_obj,
                _start_parent_verified=parent_verified,
                _node_cache=node_cache,
            )
        elif ref_str in fallback_attached:
            resolved[ref_str] = fallback_attached[ref_str]
    return resolved


def one_ref(ref: str | Citation | Sequence[str | Citation], fn: str) -> str:
    """The ref of one citation; a layer's `cite` list must hold exactly one, as in the SQL cite_* helpers."""
    if isinstance(ref, (list, tuple)):
        if len(ref) != 1:
            raise LaceleafError(
                "invalid_argument",
                f"{fn}() takes one citation and this cite list holds {len(ref)}; pass each one, such as {fn}(cite[0])",
            )
        ref = ref[0]
    return str(ref)


def read(
    core: Core,
    ref: str | Citation | Sequence[str | Citation],
    *,
    rev: Revision | None = None,
    con: duckdb.DuckDBPyConnection | None = None,
) -> Citation:
    ref_str = one_ref(ref, "read")
    rev_ctx = nullcontext(rev) if rev is not None else core._read_rev()
    with rev_ctx as active_rev:
        con_ctx = (
            closing(con.cursor())
            if con is not None
            else core._read_cursor(
                active_rev,
                targets=_citation_read_targets(active_rev, include_views=ref_str.startswith(ATTACHED_PREFIX)),
            )
        )
        with con_ctx as active_con:
            cite_obj, parent_verified = _read_in_con_checked(core, active_con, active_rev, ref_str)
            return _attach_chain_and_page(
                core, active_con, active_rev, cite_obj, _start_parent_verified=parent_verified
            )


def read_many(
    core: Core,
    refs: Sequence[str],
    *,
    ignore_errors: bool = False,
    allow_attached_views: bool = False,
    rev: Revision | None = None,
    con: duckdb.DuckDBPyConnection | None = None,
) -> dict[str, Citation]:
    """Resolve multiple citation refs against one revision and one bound DuckDB connection."""
    if not refs:
        return {}
    rev_ctx = nullcontext(rev) if rev is not None else core._read_rev()
    with rev_ctx as active_rev:
        include_views = allow_attached_views or any(r.startswith(ATTACHED_PREFIX) for r in refs)
        con_ctx = (
            closing(con.cursor())
            if con is not None
            else core._read_cursor(active_rev, targets=_citation_read_targets(active_rev, include_views=include_views))
        )
        with con_ctx as active_con:
            return _read_many_in_con(
                core,
                active_con,
                active_rev,
                refs,
                ignore_errors=ignore_errors,
                allow_attached_views=allow_attached_views,
            )


def read_chain_parents(core: Core, start: Citation) -> tuple[tuple[Citation, ...], tuple[int, int, int] | None, bool]:
    with core._read_rev() as rev, core._read_cursor(rev, targets=_citation_read_targets(rev)) as con:
        parents, _, _, complete = _resolve_chain(core, con, rev, start)
        return tuple(parents), (id(core), 0, rev.revision), complete


def _prepare_stream_query(rev: Revision, target: str) -> tuple[str, list[str], list[str] | None] | None:
    desc = rev.relations.get(target)
    if desc is None:
        return target, [], None
    if desc.policy != "view" and not desc.cite_columns:
        return None
    tref = duckdb_ref(target, desc)
    sql = f"SELECT {', '.join(q(c) for c in desc.cite_columns)} FROM {tref}" if desc.cite_columns else f"SELECT * FROM {tref}"
    return sql, list(desc.cite_columns), [target, *_citation_read_targets(rev)]


def _inferred_sql_cite_cols(core: Core, rev: Revision, sql: str, col_names: Sequence[str]) -> list[str]:
    from ..core.dep_cache import extract_sql_dependencies

    allowed_cols: set[str] = set()
    try:
        _, _, deps, _, _, uses_cites = extract_sql_dependencies(core, rev, sql)
        if uses_cites:
            allowed_cols.add("cite")
        for dep in deps:
            if dep in rev.relations:
                for anc in refresh_order(rev.relations, dep):
                    allowed_cols.update(rev.relations[anc].cite_columns)
    except LaceleafError:
        pass
    return [c for c in col_names if c in allowed_cols]


def stream_citations(core: Core, target: str, *, limit: int | None = None, params: Sequence[Any] | None = None) -> list[Citation]:
    """Stream citations from a relation name or SQL query in exact order with bounded batches."""
    if limit is not None and (type(limit) is not int or limit < 0):
        raise LaceleafError("invalid_argument", f"limit must be a non-negative integer or None, not {limit!r}")
    if limit == 0:
        return []
    with core._read_rev() as rev:
        prepared = _prepare_stream_query(rev, target)
        if prepared is None:
            return []
        sql, direct_cols, bind_targets = prepared
        with core._read_cursor(rev, targets=bind_targets) as con:
            stream_con = con.cursor()
            reader: pa.RecordBatchReader | None = None
            try:
                rel = stream_con.sql(sql, params=list(params)) if params is not None else stream_con.sql(sql)
                col_names = list(rel.columns)
                reader = rel.to_arrow_reader(max(1, min(limit * 4, 256)) if limit is not None else 8192)
                refs: list[str] = []
                if direct_cols:
                    _drain_cite_cols(reader, direct_cols, refs, limit)
                elif "unit_ref" in col_names:
                    _drain_unit_refs(con, rev, reader, refs, limit)
                elif selected := _inferred_sql_cite_cols(core, rev, sql, col_names):
                    _drain_cite_cols(reader, selected, refs, limit)
                reader.close()
                reader = None
                cache = _read_many_in_con(core, con, rev, refs)
                return [cache[r_str] for r_str in refs]
            finally:
                if reader is not None:
                    reader.close()
                stream_con.close()


def _drain_cite_cols(reader: pa.RecordBatchReader, cols: Sequence[str], out: list[str], limit: int | None) -> None:
    while True:
        try:
            batch = reader.read_next_batch()
        except StopIteration:
            return
        col_lists = [batch.column(c).to_pylist() for c in cols]
        for i in range(batch.num_rows):
            for vals in col_lists:
                v = vals[i]
                if v is None:
                    continue
                for elem in (v if isinstance(v, list) else (v,)):
                    if elem is not None:
                        out.append(str(elem))
                        if limit is not None and len(out) >= limit:
                            return


def _drain_unit_refs(con: duckdb.DuckDBPyConnection, rev: Revision, reader: pa.RecordBatchReader, out: list[str], limit: int | None) -> None:
    while True:
        try:
            batch = reader.read_next_batch()
        except StopIteration:
            return
        urefs = [str(u) for u in batch.column("unit_ref").to_pylist() if u is not None]
        by_rel: dict[str, list[str]] = {}
        for u in urefs:
            rname, sep, _ = u.partition(":")
            if sep and rname in rev.relations and rev.relations[rname].cite_columns:
                by_rel.setdefault(rname, []).append(u)
        per_unit: dict[str, list[str]] = {}
        for rname, rel_urefs in by_rel.items():
            desc = rev.relations[rname]
            uniq = list(dict.fromkeys(rel_urefs))
            sql = f"SELECT unit_ref, {', '.join(q(c) for c in desc.cite_columns)} FROM {duckdb_ref(rname, desc)} WHERE unit_ref IN ({', '.join('?' for _ in uniq)})"
            for row in con.execute(sql, uniq).fetchall():
                per_unit[str(row[0])] = [str(e) for cell in row[1:] if cell is not None for e in (cell if isinstance(cell, list) else (cell,)) if e is not None]
        for u in urefs:
            for r_str in per_unit.get(u, ()):
                out.append(r_str)
                if limit is not None and len(out) >= limit:
                    return
