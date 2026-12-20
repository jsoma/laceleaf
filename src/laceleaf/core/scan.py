"""Scan and deduplication SQL generation, core UDFs, and shared connection/attachment helpers."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import duckdb

from .. import offline as offline_mod
from ..citations import sql as citations_sql
from ..media import blobs
from ..media.byte_facts import file_text
from ..schema import lit, q
from ..storage.catalog import RelationDescriptor, Revision
from ..storage.graph import (
    WriteSummary,
    _attachments_registry,
    _source_allows_file_children,
    _splitter_parent_sql,
    duckdb_ref,
    public_kind,
)
from ..storage.row_types import (
    _ROW_DELETED,
    _ROW_HASH,
    _ROW_SEQ,
    _carries_file_key,
    _source_from_unit_ref_sql,
    _visible_schema,
)

if TYPE_CHECKING:
    from .engine import Core


class _NoOpWrite(Exception):
    def __init__(self, summary: WriteSummary) -> None:
        self.summary = summary


class _CoreStoreView:
    """Minimal view over `Core` so `laceleaf.units.Citation` resolves bucket identity and cache tokens."""

    def __init__(self, core: Core) -> None:
        self._core = core

    @property
    def root(self) -> Path:
        if not self._core.root.exists():
            self._core.root.mkdir(parents=True, exist_ok=True)
        return self._core.root

    def read_cursor(self) -> None:
        return None

    @property
    def manifest(self) -> dict[str, Any]:
        with self._core._read_rev() as rev:
            out: dict[str, Any] = {"version": rev.revision}
            att_desc = rev.relations.get("_laceleaf_attachments") or rev.relations.get("_laceleaf_remote_meta")
            raw_atts = att_desc.meta.get("attachments") if att_desc is not None else None
            if isinstance(raw_atts, dict):
                out["attachments"] = {str(k): dict(v) for k, v in raw_atts.items() if isinstance(v, dict)}
            return out


@dataclass(frozen=True, slots=True)
class _RevSnapshot:
    revision: int
    relations: Mapping[str, RelationDescriptor]
    uncommitted: bool = False


def _snapshot_rev(rev: Revision) -> _RevSnapshot:
    if isinstance(rev, _RevSnapshot):
        return rev
    return _RevSnapshot(rev.revision, rev.relations, uncommitted=hasattr(rev, "set_relation"))


def _close_quietly(con: duckdb.DuckDBPyConnection | None) -> None:
    if con is not None:
        with suppress(Exception):
            con.close()


def _close_all_quietly(cons: Sequence[duckdb.DuckDBPyConnection]) -> None:
    for con in cons:
        _close_quietly(con)


def _has_attach_errors(core: Core) -> bool:
    from ..sources import attach

    st = attach._STATES.get(core)
    return bool(st is not None and (st.errors or st.offline_views))


def _read_att_key(core: Core, rels: Mapping[str, RelationDescriptor]) -> tuple[Any, ...] | None:
    if _has_attach_errors(core):
        return None
    att_reg = _attachments_registry(rels)
    return (
        ()
        if (att_reg is None or not att_reg[1])
        else tuple(sorted((a, i.get("edition"), i.get("url"), i.get("endpoint")) for a, i in att_reg[1].items()))
    )


def dedup_keyed_sql(data_dir: Path, parts: Sequence[str], keys: Sequence[str]) -> str:
    paths = ", ".join(lit(data_dir / p) for p in parts)
    raw = f"read_parquet([{paths}], union_by_name = true)"
    if len(parts) == 1:
        return f"(SELECT * FROM {raw} WHERE NOT {_ROW_DELETED})"
    if not keys:
        # An append to a keyless table always allocates fresh unit_refs. Only
        # tombstones can repeat one, so the hash table need only hold deletions.
        return (
            f"(SELECT live.* FROM {raw} live ANTI JOIN "
            f"(SELECT unit_ref FROM {raw} WHERE {_ROW_DELETED}) gone USING (unit_ref) "
            f"WHERE NOT live.{_ROW_DELETED})"
        )
    key_sql = ", ".join(q(k) for k in keys)
    return (
        f"(SELECT * FROM ("
        f"SELECT * FROM {raw} QUALIFY row_number() OVER (PARTITION BY {key_sql} ORDER BY {_ROW_SEQ} DESC) = 1"
        f") WHERE NOT {_ROW_DELETED})"
    )


def _live_file_deps(driving_deps: Sequence[str], relations: Mapping[str, RelationDescriptor]) -> list[str]:
    out: list[str] = []
    for dep in dict.fromkeys(driving_deps):
        if dep not in relations:
            continue
        dep_desc = relations[dep]
        if (
            dep_desc.policy == "files"
            or public_kind(dep_desc) == "collection"
            or (dep_desc.policy == "derived" and _carries_file_key(dep_desc))
        ) and any(c == "file" for c, _ in dep_desc.schema):
            out.append(dep)
    return out


def _dep_live_predicate(dep: str, dep_desc: RelationDescriptor, *, grouped_selection: bool) -> str:
    dep_ref = duckdb_ref(dep, dep_desc)
    parent_expr = _splitter_parent_sql(
        allow_file_children=_source_allows_file_children(dep_desc),
        col="_b.input_unit_ref",
    )
    if grouped_selection:
        return (
            f"EXISTS (SELECT 1 FROM {dep_ref} _d "
            f"WHERE _d.unit_ref = _b.input_unit_ref OR _d.unit_ref = ({parent_expr}) "
            "OR starts_with(_b.input_unit_ref, '_group:'))"
        )
    if dep_desc.policy != "view":
        return (
            f"EXISTS (SELECT 1 FROM {dep_ref} _d "
            f"WHERE _d.unit_ref = coalesce({parent_expr}, _b.input_unit_ref))"
        )
    # Keep the two equality joins separate. An OR inside one correlated
    # subquery makes DuckDB compare every probe against every input file.
    return (
        f"(EXISTS (SELECT 1 FROM {dep_ref} _d WHERE _d.unit_ref = _b.input_unit_ref) "
        f"OR EXISTS (SELECT 1 FROM {dep_ref} _d WHERE _d.unit_ref = ({parent_expr})))"
    )


def _derived_live_predicate(
    driving_deps: Sequence[str],
    relations: Mapping[str, RelationDescriptor],
    live_file_deps: Sequence[str],
    *,
    selection: bool,
    grouped_selection: bool,
) -> str:
    live_file_set = set(live_file_deps)
    dep_preds: list[str] = ["_laceleaf_f.unit_ref IS NOT NULL"] if live_file_deps else []
    for dep in driving_deps:
        if dep not in relations or dep in live_file_set:
            continue
        dep_desc = relations[dep]
        if dep_desc.policy == "view" and not dep_desc.meta.get("has_unit_ref"):
            continue
        dep_preds.append(_dep_live_predicate(dep, dep_desc, grouped_selection=grouped_selection))
    if selection and not grouped_selection:
        # ungrouped selection: the single call over a whole selection stays visible even when empty
        dep_preds.append("starts_with(_b.input_unit_ref, '_group:')")
    return " OR ".join(dep_preds) if dep_preds else "false"


def _live_file_join_sql(
    base: str,
    live_file_deps: Sequence[str],
    relations: Mapping[str, RelationDescriptor],
    vis_schema: Sequence[tuple[str, str]],
    live_pred: str,
    *,
    has_src_disc: bool,
) -> str:
    files_union = " UNION ALL ".join(
        f"SELECT unit_ref, file FROM {duckdb_ref(dep, relations[dep])}" for dep in live_file_deps
    )
    file_join_key = (
        f"coalesce({_splitter_parent_sql(allow_file_children=True, col='_b.input_unit_ref')}, "
        "_b.input_unit_ref)"
    )
    visible_b = ", ".join(
        f"coalesce(_laceleaf_f.file, _b.{q(c)}) AS {q(c)}"
        if c == "file"
        else (
            f"coalesce(_b.{q(c)}, {_source_from_unit_ref_sql('_b.input_unit_ref')}) AS {q(c)}"
            if (has_src_disc and c == "source")
            else f"_b.{q(c)}"
        )
        for c, _ in vis_schema
    )
    return (
        f"(SELECT {visible_b} FROM "
        f"{base} AS _b "
        f"LEFT JOIN ({files_union}) _laceleaf_f ON _laceleaf_f.unit_ref = {file_join_key} "
        f"WHERE NOT _b.{_ROW_DELETED} "
        f"AND (_b.input_unit_ref IS NULL OR {live_pred}))"
    )


def _derived_input_scan_sql(
    desc: RelationDescriptor,
    relations: Mapping[str, RelationDescriptor],
    raw: str,
    vis_schema: Sequence[tuple[str, str]],
    visible: str,
    *,
    has_src_disc: bool,
) -> str:
    selection = bool(desc.meta.get("selection"))
    # A selection tool's call `_group:g<key hash>.<members hash>` is its group's: the part before the
    # dot is stable, so the group's newer membership replaces its earlier rows.
    part_by = (
        "CASE WHEN starts_with(input_unit_ref, '_group:') THEN split_part(input_unit_ref, '.', 1) "
        "ELSE input_unit_ref END"
        if selection
        else "input_unit_ref"
    )
    base = (
        f"(SELECT * FROM {raw} QUALIFY {_ROW_SEQ} = max({_ROW_SEQ}) OVER (PARTITION BY {part_by}))"
        if len(desc.parts) > 1
        else raw
    )
    raw_sources = desc.meta.get("sources")
    driving_deps: Sequence[str] = (
        [str(s) for s in raw_sources] if isinstance(raw_sources, list) else desc.dependencies
    )
    grouped_selection = selection and bool(desc.meta.get("group_by"))
    live_file_deps = _live_file_deps(driving_deps, relations) if (not selection and _carries_file_key(desc)) else []
    live_pred = _derived_live_predicate(
        driving_deps, relations, live_file_deps, selection=selection, grouped_selection=grouped_selection,
    )
    if live_file_deps:
        return _live_file_join_sql(
            base, live_file_deps, relations, vis_schema, live_pred, has_src_disc=has_src_disc,
        )
    return (
        f"(SELECT {visible} FROM {base} AS _b "
        f"WHERE NOT _b.{_ROW_DELETED} "
        f"AND (_b.input_unit_ref IS NULL OR {live_pred}))"
    )


def footer_null_counts(data_dir: Path, desc: RelationDescriptor, columns: Sequence[str],
                       expected_rows: int) -> dict[str, int]:
    """Physical null counts are usable only when every stored row is visible exactly once."""
    import pyarrow.parquet as pq

    if not desc.parts or desc.policy == "view":
        return {}
    wanted = set(columns).intersection(dict(_visible_schema(desc)))
    if desc.policy == "derived":
        wanted.difference_update(("file", "source"))  # May be supplied by the input relation.
    sums = dict.fromkeys(wanted, 0)
    rows = 0
    for part in desc.parts:
        if not sums:
            return {}
        meta = pq.read_metadata(data_dir / part)
        rows += meta.num_rows
        if rows > expected_rows:
            return {}
        indices = {col.path: i for i in range(meta.num_columns)
                   if (col := meta.schema.column(i)).max_repetition_level == 0
                   and col.max_definition_level <= 1 and col.path == col.name}
        for name in list(sums):
            if name not in indices:
                del sums[name]  # Nested fields or older parts with a different schema.
                continue
            for i in range(meta.num_row_groups):
                stats = meta.row_group(i).column(indices[name]).statistics
                if stats is None or not stats.has_null_count:
                    del sums[name]
                    break
                sums[name] += stats.null_count
    return sums if rows == expected_rows else {}


def scan_sql(data_dir: Path, desc: RelationDescriptor, relations: Mapping[str, RelationDescriptor]) -> str:
    vis_schema = _visible_schema(desc)
    has_src_disc = desc.policy == "derived" and bool(desc.meta.get("source_discriminator"))
    if not desc.parts:
        cols = ", ".join(f"CAST(NULL AS {t}) AS {q(c)}" for c, t in vis_schema)
        return f"(SELECT {cols} WHERE false)"
    if desc.policy == "keyed" and len(desc.parts) == 1:
        # A single written or compacted keyed part has the exact public column order.
        return (
            f"(SELECT * EXCLUDE ({_ROW_HASH}, {_ROW_SEQ}, {_ROW_DELETED}) "
            f"FROM {dedup_keyed_sql(data_dir, desc.parts, desc.keys)})"
        )
    visible = ", ".join(
        f"coalesce({q(c)}, {_source_from_unit_ref_sql()}) AS {q(c)}" if (has_src_disc and c == "source") else q(c)
        for c, _ in vis_schema
    )
    if desc.policy in ("keyed", "files"):
        return f"(SELECT {visible} FROM {dedup_keyed_sql(data_dir, desc.parts, desc.keys)})"
    paths = ", ".join(lit(data_dir / p) for p in desc.parts)
    raw = f"read_parquet([{paths}], union_by_name = true)"
    if desc.policy == "derived":
        empty_cols = ", ".join(
            f"CAST(NULL AS {t}) AS {q(c)}"
            for c, t in (("unit_ref", "VARCHAR"), *desc.schema, (_ROW_SEQ, "BIGINT"), (_ROW_DELETED, "BOOLEAN"))
        )
        raw = f"(SELECT * FROM {raw} UNION ALL BY NAME SELECT {empty_cols} WHERE false)"
        if any(c == "input_unit_ref" for c, _ in desc.schema):
            return _derived_input_scan_sql(desc, relations, raw, vis_schema, visible, has_src_disc=has_src_disc)
    return f"(SELECT {visible} FROM {raw})"


def _make_laceleaf_text_chars(blobs_dir: Path | None, *, offline: bool = False) -> Callable[[str | None], int]:
    resolved_blobs = blobs_dir.resolve() if blobs_dir is not None else None

    def _laceleaf_text_chars(path: str | None) -> int:
        if not path:
            return 0
        p = Path(path)
        if resolved_blobs is not None:
            if not p.is_absolute():
                p = resolved_blobs / p
            if p.name in ("", ".", "..") or not (p.parent.resolve() / p.name).is_relative_to(resolved_blobs):
                raise ValueError("path escapes blobs directory")
            if not p.is_symlink() and not p.resolve().is_relative_to(resolved_blobs):
                raise ValueError("path escapes blobs directory")
        with offline_mod.offline_scope(offline):
            if not blobs.available(p):
                return 0
            return len(file_text(str(p)))

    return _laceleaf_text_chars


def install_core_udfs(
    con: duckdb.DuckDBPyConnection,
    *,
    blobs_dir: Path | None = None,
    offline: bool = False,
) -> None:
    with suppress(duckdb.CatalogException, duckdb.NotImplementedException):
        con.create_function(
            "laceleaf_text_chars",
            _make_laceleaf_text_chars(blobs_dir, offline=offline),
            [duckdb.sqltype("VARCHAR")],
            duckdb.sqltype("BIGINT"),
            side_effects=False,
        )


def install_sql_helpers(
    con: duckdb.DuckDBPyConnection,
    *,
    blobs_dir: Path | None = None,
    offline: bool = False,
) -> None:
    citations_sql.install_citation_macros(con)
    install_core_udfs(con, blobs_dir=blobs_dir, offline=offline)
