"""Read pinned selections, side inputs and carried values for a run."""
from __future__ import annotations

from collections.abc import Collection, Iterator, Mapping, Sequence
from contextlib import closing, nullcontext
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Protocol

import duckdb
import pyarrow as pa

from ..core import bind as core_bind
from ..core.engine import Core, duckdb_evidence_ref, duckdb_ref
from ..errors import LaceleafError
from ..schema import duck_to_arrow, lit, q
from ..storage.catalog import RelationDescriptor, Revision
from ..storage.refs import page_ref, parse_chunk, parse_file_unit, parse_region

type RowData = dict[str, Any]
_IMMUTABLE_SCALARS: frozenset[type[Any]] = frozenset((str, int, float, bool, bytes, type(None)))


def copy_value(value: Any) -> Any:
    """`value` itself when nothing can change it in place, else a deep copy."""
    return value if type(value) in _IMMUTABLE_SCALARS else deepcopy(value)


def copy_row(row: RowData) -> RowData:
    """A copy of `row` a tool can change without touching the run's own row."""
    return {k: copy_value(v) for k, v in row.items()} if type(row) is dict else deepcopy(row)
# A side input is named by its key. Its value is the join: None (whole relation), a shared column, a
# (left, right) column pair, or (relation, left, right) when the key is an alias, so one relation can be
# read twice under two names (a layer both used and referenced).
type SideInputs = Mapping[str, str | tuple[str, str] | tuple[str, str, str] | None]


def _side_relation(name: str, spec: object) -> str:
    return str(spec[0]) if isinstance(spec, tuple) and len(spec) == 3 else name


def _side_relations(references: SideInputs) -> list[str]:
    return sorted({_side_relation(n, s) for n, s in references.items()})


type CallInputs = tuple[RowData, dict[str, list[RowData]]]
type CarrySpec = Mapping[str, str] | Sequence[Sequence[str]]


class SelectionLike(Protocol):
    """Pinned selection handle produced by `plan.select`."""

    sql: str
    con: duckdb.DuckDBPyConnection
    handle: Any
    revision: int
    deps: tuple[str, ...]
    name: str | None
    ordered: bool


def _normalize_carry_columns(carry_columns: CarrySpec | None, tool_columns: Sequence[Sequence[str]]) -> dict[str, str]:
    """Validate and normalize ordered `(column, duck_type)` pairs carried from the source into the layer."""
    if not carry_columns:
        return {}
    pairs = list(carry_columns.items()) if isinstance(carry_columns, Mapping) else list(carry_columns)
    carried: dict[str, str] = {}
    seen_lower: set[str] = set()
    tool_lower = {name.lower() for name, _ in tool_columns}
    for entry in pairs:
        if isinstance(entry, (str, bytes)) or len(entry) != 2:
            raise LaceleafError("invalid_argument", "carry_columns entries must be (name, duck_type) pairs")
        col, dtype = entry[0], entry[1]
        if not isinstance(col, str) or not col or not isinstance(dtype, str) or not dtype.strip():
            raise LaceleafError("invalid_argument", f"invalid carry_columns entry {entry!r}")
        low = col.lower()
        if low in ("unit_ref", "input_unit_ref") or low.startswith("_laceleaf"):
            raise LaceleafError("invalid_argument", f"carried column {col!r} is reserved by laceleaf")
        if low in seen_lower:
            raise LaceleafError("invalid_argument", f"duplicate carried column {col!r}")
        if low in tool_lower:
            raise LaceleafError(
                "name_collision",
                f"column {col!r} reuses a carried source key name; omit it from columns= or rename it",
            )
        duck_to_arrow(dtype)
        seen_lower.add(low)
        carried[col] = dtype.strip()
    return carried


def _sql_target(relations: Mapping[str, RelationDescriptor], name: str) -> str:
    desc = relations.get(name)
    if desc is not None:
        return duckdb_ref(name, desc)
    alias, dot, rel_name = name.partition(".")
    return f"{q(alias)}.{q(rel_name)}" if dot else duckdb_ref(name, None)


def _owner_of_ref(ref: str, relations: Mapping[str, RelationDescriptor]) -> tuple[str | None, str]:
    """Resolve a page, clip, plugin unit, chunk, region, or row `unit_ref` to `(owner_relation_or_None, owner_unit_ref)`."""
    base = ref
    if (chunk := parse_chunk(base)) is not None:
        base = chunk.parent_ref
    elif (region := parse_region(base)) is not None:
        base = region.parent_ref
    prefix = base.partition(":")[0]
    if (parsed := parse_file_unit(prefix, base)) is not None:
        base = parsed.file_ref
        prefix = base.partition(":")[0]
    if prefix.startswith("_files__"):
        raw_desc = relations.get(prefix)
        pub = (
            str(raw_desc.meta["public_name"])
            if raw_desc is not None and isinstance(raw_desc.meta.get("public_name"), str)
            else prefix[len("_files__"):]
        )
        if pub in relations:
            return pub, base
        if prefix in relations:
            return prefix, base
        return None, base
    return (prefix if prefix in relations else None), base


def _ref_aliases(
    con: duckdb.DuckDBPyConnection,
    table: str,
    cache: dict[str, tuple[str, str]],
) -> tuple[str, str]:
    """Pick `(src_alias, ord_alias)` guaranteed not to collide (case-insensitively) with any column of `table`."""
    cached = cache.get(table)
    if cached is not None:
        return cached
    used = {str(r[0]).lower() for r in con.execute(f"DESCRIBE SELECT * FROM {table}").fetchall()}
    aliases: list[str] = []
    for base in ("_laceleaf_src_ref", "_laceleaf_ord"):
        alias = base
        n = 0
        while alias.lower() in used:
            n += 1
            alias = f"{base}_{n}"
        used.add(alias.lower())
        aliases.append(alias)
    result = (aliases[0], aliases[1])
    cache[table] = result
    return result


def _append_arrow_sides(tbl: pa.Table, name: str, inputs: dict[str, CallInputs]) -> None:
    if tbl.num_rows == 0:
        return
    srcs = tbl.column(0).to_pylist()
    rows = tbl.remove_column(0).to_pylist()
    buckets = {src: entry[1][name] for src, entry in inputs.items()}
    for src, rec in zip(srcs, rows, strict=True):
        if (dst := buckets.get(src)) is not None:
            dst.append(rec)


@dataclass(frozen=True, slots=True)
class _OwnerRefSpec:
    name: str
    ordered_table: str
    src_alias: str
    ord_alias: str
    left: str
    right: str


def _read_owner_references_on(
    con: duckdb.DuckDBPyConnection,
    rev: Revision,
    spec: _OwnerRefSpec,
    refs: Collection[str],
    inputs: dict[str, CallInputs],
    owner_cols_cache: dict[str, set[str]],
) -> None:
    by_owner: dict[str, list[tuple[str, str]]] = {}
    for ref in refs:
        owner_rel, owner_ref = _owner_of_ref(ref, rev.relations)
        if owner_rel is None:
            raise LaceleafError("invalid_argument", f"keyed reference column {spec.left!r} is not in the selection")
        by_owner.setdefault(owner_rel, []).append((ref, owner_ref))
    for owner_rel, pairs in by_owner.items():
        owner_table = _sql_target(rev.relations, owner_rel)
        owner_cols = owner_cols_cache.get(owner_rel)
        if owner_cols is None:
            owner_cols = {str(r[0]) for r in con.execute(f"DESCRIBE SELECT * FROM {owner_table}").fetchall()}
            owner_cols_cache[owner_rel] = owner_cols
        if spec.left not in owner_cols:
            raise LaceleafError("invalid_argument", f"keyed reference column {spec.left!r} is not in source {owner_rel!r}")
        vals = ", ".join(f"({lit(u)}, {lit(o)})" for u, o in pairs)
        sql = (
            f"SELECT s.unit_ref AS {q(spec.src_alias)}, r.* EXCLUDE ({q(spec.ord_alias)}) "
            f"FROM (VALUES {vals}) s(unit_ref, owner_ref) "
            f"JOIN {owner_table} _o ON _o.unit_ref = s.owner_ref "
            f"JOIN {spec.ordered_table} ON _o.{q(spec.left)} = r.{q(spec.right)} "
            f"ORDER BY s.unit_ref, r.{q(spec.ord_alias)}"
        )
        _append_arrow_sides(con.sql(sql).to_arrow_table(), spec.name, inputs)


def _read_references_on(
    con: duckdb.DuckDBPyConnection,
    rev: Revision,
    source_sql: str,
    references: SideInputs,
    refs: Collection[str],
    inputs: dict[str, CallInputs],
    *,
    source_cols: Collection[str] | None = None,
) -> None:
    if not references or not refs:
        return
    where = " WHERE s.unit_ref IN (" + ", ".join(lit(ref) for ref in refs) + ")"
    src_cols: set[str] | None = set(source_cols) if source_cols is not None else None
    owner_cols_cache: dict[str, set[str]] = {}
    ref_alias_cache: dict[str, tuple[str, str]] = {}
    for name, spec in references.items():
        target = _side_relation(name, spec)
        table = _sql_target(rev.relations, target)   # local, project, or attached edition view
        src_alias, ord_alias = _ref_aliases(con, table, ref_alias_cache)
        ordered_table = f"(SELECT *, row_number() OVER () AS {q(ord_alias)} FROM {table}) r"
        if spec is None:
            join = f"CROSS JOIN {ordered_table}"
        else:
            left, right = (spec, spec) if isinstance(spec, str) else spec[-2:]
            if src_cols is None:
                src_cols = {str(r[0]) for r in con.execute(f"DESCRIBE SELECT * FROM {source_sql}").fetchall()}
            if left not in src_cols:
                _read_owner_references_on(
                    con,
                    rev,
                    _OwnerRefSpec(name, ordered_table, src_alias, ord_alias, left, right),
                    refs,
                    inputs,
                    owner_cols_cache,
                )
                continue
            join = f"JOIN {ordered_table} ON s.{q(left)} = r.{q(right)}"
        sql = (
            f"SELECT s.unit_ref AS {q(src_alias)}, r.* EXCLUDE ({q(ord_alias)}) "
            f"FROM {source_sql} s {join}{where} "
            f"ORDER BY s.unit_ref, r.{q(ord_alias)}"
        )
        _append_arrow_sides(con.sql(sql).to_arrow_table(), name, inputs)


def _read_inputs(core: Core, rev: Revision, source: str, references: SideInputs,
                 refs: Collection[str]) -> dict[str, CallInputs]:
    """Match in DuckDB so composite values, NULL and implicit casts follow its join semantics."""
    where = " WHERE s.unit_ref IN (" + ", ".join(lit(ref) for ref in refs) + ")"
    src_ref = _sql_target(rev.relations, source)
    src_targets = [source] if source in rev.relations else None
    with core._read_cursor(rev, targets=src_targets) as con:
        cur = con.execute(f"SELECT s.* FROM {src_ref} s{where} ORDER BY s.unit_ref")
        cols = [d[0] for d in (cur.description or ())]
        rows = [dict(zip(cols, r, strict=True)) for r in cur.fetchall()]
    inputs: dict[str, CallInputs] = {}
    for row in rows:
        ref = row["unit_ref"]
        if ref is None or ref in inputs:
            raise LaceleafError("invalid_argument", "a run source needs one row per distinct non-null unit_ref")
        inputs[ref] = (row, {name: [] for name in references})
    if references:
        side_rels = _side_relations(references)
        ref_targets: list[str] | None
        if source in rev.relations and all(rel in rev.relations for rel in side_rels):
            ref_targets = [source, *side_rels]
            src_cols = set(rows[0].keys()) if rows else None
            if src_cols is None or any(
                spec is not None and ((spec if isinstance(spec, str) else spec[-2]) not in src_cols)
                for spec in references.values()
            ):
                for r in refs:
                    owner_rel, _ = _owner_of_ref(r, rev.relations)
                    if owner_rel is not None:
                        ref_targets.append(owner_rel)
        else:
            ref_targets = None
        with closing(core_bind.bind_connection(core, rev, targets=ref_targets)) as con:
            _read_references_on(con, rev, src_ref, references, refs, inputs, source_cols=(rows[0].keys() if rows else None))
    return inputs


def _read_sql_inputs(core: Core, rev: Revision, source_sql: str, references: SideInputs,
                     refs: Collection[str]) -> dict[str, CallInputs]:
    """Re-read a SQL selection's rows for `refs` on `rev` during mid-run staleness verification."""
    where = " WHERE s.unit_ref IN (" + ", ".join(lit(ref) for ref in refs) + ")"
    wrapped = f"({source_sql})"
    with closing(core_bind.bind_connection(core, rev)) as con:
        cursor = con.execute(f"SELECT s.* FROM {wrapped} s{where} ORDER BY s.unit_ref")
        cols = [col[0] for col in cursor.description]
        inputs: dict[str, CallInputs] = {}
        for values in cursor.fetchall():
            row = dict(zip(cols, values, strict=True))
            ref = row.get("unit_ref")
            if not isinstance(ref, str) or ref in inputs:
                raise LaceleafError("invalid_argument", "a run source needs one row per distinct non-null unit_ref")
            inputs[ref] = (row, {name: [] for name in references})
        _read_references_on(con, rev, wrapped, references, refs, inputs, source_cols=cols)
    return inputs


def _input_windows(core: Core, rev: Revision, source: str, references: SideInputs,
                   size: int) -> Iterator[tuple[str, CallInputs]]:
    """Stream source IDs from one pinned cursor; materialize only this window's tool arguments."""
    src_ref = _sql_target(rev.relations, source)
    src_targets = [source] if source in rev.relations else None
    with closing(core_bind.bind_connection(core, rev, targets=src_targets)) as con:
        cursor = con.execute(f"SELECT unit_ref FROM {src_ref} ORDER BY unit_ref")
        last = None
        while batch := cursor.fetchmany(size):
            refs = [row[0] for row in batch]
            if any(not isinstance(ref, str) for ref in refs):
                raise LaceleafError("invalid_argument", "run source unit_ref must be non-null text")
            if refs[0] == last or len(set(refs)) != len(refs):
                raise LaceleafError("invalid_argument", "run source unit_ref values must be distinct and non-null")
            last = refs[-1]
            yield from _read_inputs(core, rev, source, references, refs).items()


def _read_selection_refs(
    selection: SelectionLike,
    rev: Revision,
    references: SideInputs,
    refs: Sequence[str],
) -> dict[str, CallInputs]:
    """Fetch specific `unit_ref` rows and their side inputs directly from a pinned `Selection.con`."""
    if not refs:
        return {}
    wrapped = f"({selection.sql})"
    in_list = ", ".join(lit(r) for r in refs)
    with closing(selection.con.cursor()) as src_con:
        cursor = src_con.execute(f"SELECT s.* FROM {wrapped} s WHERE s.unit_ref IN ({in_list})")
        cols = [col[0] for col in cursor.description]
        if "unit_ref" not in cols:
            raise LaceleafError("invalid_argument", "run source selection must include a unit_ref column")
        inputs: dict[str, CallInputs] = {}
        found_refs: list[str] = []
        for values in cursor.fetchall():
            row = dict(zip(cols, values, strict=True))
            ref = row["unit_ref"]
            if not isinstance(ref, str) or ref in inputs:
                continue
            found_refs.append(ref)
            inputs[ref] = (row, {name: [] for name in references})
        if references and found_refs:
            _read_references_on(src_con, rev, wrapped, references, found_refs, inputs, source_cols=cols)
    return inputs


def _selection_windows(
    selection: SelectionLike,
    rev: Revision,
    references: SideInputs,
    size: int,
) -> Iterator[tuple[str, CallInputs]]:
    """Stream rows directly from a pinned `Selection.con` without reopening at head."""
    wrapped = f"({selection.sql})"
    order_clause = "" if getattr(selection, "ordered", False) else " ORDER BY s.unit_ref"
    seen: set[str] = set()
    with closing(selection.con.cursor()) as src_con:
        cursor = src_con.execute(f"SELECT s.* FROM {wrapped} s{order_clause}")
        cols = [col[0] for col in cursor.description]
        if "unit_ref" not in cols:
            raise LaceleafError("invalid_argument", "run source selection must include a unit_ref column")
        ref_con = selection.con.cursor() if references else None
        try:
            while batch := cursor.fetchmany(size):
                inputs: dict[str, CallInputs] = {}
                refs: list[str] = []
                for values in batch:
                    row = dict(zip(cols, values, strict=True))
                    ref = row["unit_ref"]
                    if not isinstance(ref, str):
                        raise LaceleafError("invalid_argument", "run source unit_ref must be non-null text")
                    if ref in seen:
                        raise LaceleafError("invalid_argument", "run source unit_ref values must be distinct and non-null")
                    seen.add(ref)
                    refs.append(ref)
                    inputs[ref] = (row, {name: [] for name in references})
                if ref_con is not None:
                    _read_references_on(ref_con, rev, wrapped, references, refs, inputs, source_cols=cols)
                yield from inputs.items()
        finally:
            if ref_con is not None:
                ref_con.close()


def _attached_cite_columns(core: Core, rev: Revision, target: str) -> tuple[bool, tuple[str, ...]]:
    """Return `(is_attached, cite_columns)` for `target` when it names a relation in a pinned edition."""
    from ..sources import attach

    found = attach.split(core, target, rev)
    if found is None:
        return False, ()
    alias, rel_name = found
    ed_id = attach.pin(core, target, rev)
    if ed_id is None:
        return True, ()
    st = attach._state(core)
    if ed_id not in st.reads or alias in st.errors:
        attach.sql_name(core, target, rev)
    rel_meta = st.reads.get(ed_id, {}).get(rel_name)
    if not isinstance(rel_meta, Mapping):
        return True, ()
    cols = rel_meta.get("cite_columns")
    if not isinstance(cols, Sequence) or isinstance(cols, (str, bytes)):
        return True, ()
    return True, tuple(str(c) for c in cols)


@dataclass(frozen=True, slots=True)
class _CiteScope:
    """Output columns and target mode used to filter carried-citation evidence lookups."""

    cite_cols: tuple[str, ...] = ()
    doc_cols: tuple[str, ...] = ()
    is_selection_target: bool = False


def _evidence_owners(rev: Revision, unit_refs: Collection[str]) -> dict[str, list[str]]:
    by_owner: dict[str, list[str]] = {}
    for u in unit_refs:
        owner, sep, _ = u.partition(":")
        if sep and owner in rev.relations and rev.relations[owner].policy != "view" and rev.relations[owner].cite_columns:
            by_owner.setdefault(owner, []).append(u)
    return by_owner


def _carried_refs_for_units(
    core: Core,
    rev: Revision,
    unit_refs: Collection[str],
    *,
    cites: Collection[str] | None = None,
) -> dict[str, set[str]]:
    """Actual declared citation refs carried by each `unit_ref`'s owning relation (immune to view column aliases)."""
    by_owner = _evidence_owners(rev, unit_refs)
    if not by_owner:
        return {}
    uniq_cites: list[str] | None = None
    if cites is not None:
        uniq_cites = list(dict.fromkeys(cites))
        if not uniq_cites:
            return {}
    carried: dict[str, set[str]] = {}
    with core._read_cursor(rev, targets=list(by_owner)) as con:
        for owner, urefs in by_owner.items():
            uniq = list(dict.fromkeys(urefs))
            ev_ref = duckdb_evidence_ref(owner, rev.relations[owner])
            if uniq_cites is None:
                rows = con.execute(
                    f"SELECT DISTINCT result_ref, cite FROM {ev_ref} "
                    f"WHERE result_ref IN (SELECT unnest($1::VARCHAR[]))",
                    [uniq],
                ).fetchall()
            else:
                rows = con.execute(
                    f"SELECT DISTINCT result_ref, cite FROM {ev_ref} "
                    f"WHERE result_ref IN (SELECT unnest($1::VARCHAR[])) "
                    f"AND cite IN (SELECT unnest($2::VARCHAR[]))",
                    [uniq, uniq_cites],
                ).fetchall()
            for res_ref, cite_ref in rows:
                if cite_ref is not None:
                    carried.setdefault(str(res_ref), set()).add(str(cite_ref))
    return carried


def _verify_carried_cites_for_group(
    core: Core,
    rev: Revision,
    unit_refs: Collection[str],
    cites: Collection[str],
) -> set[str]:
    """Verify which `cites` are carried by any `unit_ref` in a group using a set anti-join (0 rows fetched on match)."""
    remaining = set(cites)
    by_owner = _evidence_owners(rev, unit_refs) if remaining else {}
    if not by_owner:
        return set()
    found: set[str] = set()
    with core._read_cursor(rev, targets=list(by_owner)) as con:
        for owner, urefs in by_owner.items():
            if not remaining:
                break
            uniq_u = list(dict.fromkeys(urefs))
            uniq_c = list(remaining)
            ev_ref = duckdb_evidence_ref(owner, rev.relations[owner])
            missing_rows = con.execute(
                f"SELECT req.cite FROM (SELECT unnest($1::VARCHAR[]) AS cite) req "
                f"WHERE NOT EXISTS ("
                f"SELECT 1 FROM {ev_ref} ev "
                f"WHERE ev.result_ref IN (SELECT unnest($2::VARCHAR[])) AND ev.cite = req.cite"
                f")",
                [uniq_c, uniq_u],
            ).fetchall()
            still_missing = {str(r[0]) for r in missing_rows}
            found.update(remaining - still_missing)
            remaining = still_missing
    return found


def _collect_attached_side_cites(
    ref_rows: Sequence[RowData],
    att_cite_cols: Sequence[str],
    prefix: str,
    allowed: set[str],
) -> None:
    for rrow in ref_rows:
        for col in att_cite_cols:
            val = rrow.get(col)
            if isinstance(val, str) and val.startswith(prefix):
                allowed.add(val)
            elif isinstance(val, list):
                allowed.update(item for item in val if isinstance(item, str) and item.startswith(prefix))


def _unit_direct_refs(
    core: Core,
    rev: Revision,
    ref: str,
    sides: Mapping[str, list[RowData]],
    *,
    references: SideInputs | None = None,
    row: Mapping[str, Any] | None = None,
) -> tuple[list[str], set[str]]:
    """Collect a unit's own/side `unit_refs` and direct non-evidence allowed refs without querying evidence tables."""
    from ..citations import ATTACHED_PREFIX

    unit_refs: list[str] = [ref]
    if (chunk := parse_chunk(ref)) is not None:
        unit_refs.append(chunk.parent_ref)
    elif (region := parse_region(ref)) is not None:
        raw_target = row.get("_target_ref") if isinstance(row, Mapping) else None
        if isinstance(raw_target, str) and raw_target:
            unit_refs.append(raw_target)
        elif region.parent_ref.startswith("_files__"):
            unit_refs.append(page_ref(region.parent_ref, region.page) if region.page is not None else region.parent_ref)
        if not region.parent_ref.startswith("_files__"):
            unit_refs.append(region.parent_ref)
    elif (parsed := parse_file_unit(ref.partition(":")[0], ref)) is not None and parsed.file_ref != ref:
        unit_refs.append(parsed.file_ref)
    allowed: set[str] = set()
    for side_name, ref_rows in sides.items():
        target = (
            _side_relation(side_name, references[side_name])
            if (references is not None and side_name in references)
            else side_name.removeprefix("ref:")
        )
        is_attached, att_cite_cols = (
            _attached_cite_columns(core, rev, target) if target not in rev.relations else (False, ())
        )
        if is_attached:
            _collect_attached_side_cites(ref_rows, att_cite_cols, ATTACHED_PREFIX, allowed)
        else:
            unit_refs.extend(u for rrow in ref_rows if isinstance((u := rrow.get("unit_ref")), str))
    allowed.update(f"unit:{u}" for u in unit_refs)
    for extra_attached in core._attached_carried.values():
        allowed.update(extra_attached)
    return unit_refs, allowed


def _iter_raw_cite_items(raw: Any, cite_cols: Sequence[str], doc_cols: Sequence[str]) -> Iterator[Any]:
    from ..units import Citation, Document

    records = [raw] if isinstance(raw, Mapping) else raw
    if not isinstance(records, list):
        return
    for record in records:
        if not isinstance(record, Mapping):
            continue
        for d_col in doc_cols:
            d_val = record.get(d_col)
            if isinstance(d_val, Document) and isinstance(d_val.cite, Citation):
                yield d_val.cite
        for c_col in cite_cols:
            c_val = record.get(c_col)
            if c_val is None:
                continue
            if isinstance(c_val, (list, tuple)):
                for v in c_val:
                    yield from (v if isinstance(v, (list, tuple)) else (v,))
            else:
                yield c_val


def _needed_cite_refs(item: Any, ref: str, direct_allowed: set[str]) -> tuple[str, ...]:
    from ..citations import ATTACHED_PREFIX, _citation_object_allowed, _citation_object_lookup_keys
    from ..units import Citation

    if isinstance(item, Citation):
        c_ref = item.ref
        if c_ref.startswith(ATTACHED_PREFIX):
            return () if c_ref in direct_allowed else (c_ref,)
        if _citation_object_allowed(item, ref, direct_allowed):
            return ()
        return tuple(k for k in _citation_object_lookup_keys(item) if k not in direct_allowed)
    if isinstance(item, str) and item not in direct_allowed:
        try:
            item.encode("utf-8")
        except UnicodeEncodeError:
            return ()
        return (item,)
    return ()


def _extract_needed_cites(
    ref: str,
    raw: Any,
    scope: _CiteScope,
    direct_allowed: set[str],
) -> list[str]:
    """Collect valid UTF-8 citation lookup keys in `raw` not already satisfied by `direct_allowed`."""
    if not scope.cite_cols and not scope.doc_cols:
        return []
    needed: list[str] = []
    seen: set[str] = set()
    for item in _iter_raw_cite_items(raw, scope.cite_cols, scope.doc_cols):
        for c_ref in _needed_cite_refs(item, ref, direct_allowed):
            if c_ref not in seen:
                seen.add(c_ref)
                needed.append(c_ref)
    return needed


def _unit_allowed_refs(
    core: Core,
    rev: Revision,
    ref: str,
    sides: Mapping[str, list[RowData]],
    *,
    references: SideInputs | None = None,
    raw: Any = None,
    scope: _CiteScope | None = None,
    row: Mapping[str, Any] | None = None,
) -> set[str]:
    """Per-unit forwarding allow set built from actual source and joined reference unit_refs (never view aliases)."""
    unit_refs, allowed = _unit_direct_refs(core, rev, ref, sides, references=references, row=row)
    if raw is not None and scope is not None:
        needed = _extract_needed_cites(ref, raw, scope, allowed)
        if not needed:
            return allowed
        if scope.is_selection_target:
            allowed.update(_verify_carried_cites_for_group(core, rev, unit_refs, needed))
            return allowed
        carried = _carried_refs_for_units(core, rev, unit_refs, cites=needed)
    else:
        carried = _carried_refs_for_units(core, rev, unit_refs)
    for u in unit_refs:
        allowed.update(carried.get(u, ()))
    return allowed


def _batch_allowed_refs(
    core: Core,
    rev: Revision,
    items: Sequence[tuple[str, Mapping[str, list[RowData]], Any] | tuple[str, Mapping[str, list[RowData]], Any, Mapping[str, Any] | None]],
    *,
    references: SideInputs | None = None,
    scope: _CiteScope,
) -> dict[str, set[str]]:
    """Build per-unit allowed ref sets for a batch in O(1) evidence query per upstream evidence owner."""
    if not items or (not scope.cite_cols and not scope.doc_cols):
        return {}
    per_unit: list[tuple[str, list[str], set[str], list[str]]] = []
    all_unit_refs: list[str] = []
    all_cites: list[str] = []
    for entry in items:
        if len(entry) == 4:
            ref, sides, raw, row = entry
        else:
            ref, sides, raw = entry
            row = None
        unit_refs, direct_allowed = _unit_direct_refs(core, rev, ref, sides, references=references, row=row)
        needed = _extract_needed_cites(ref, raw, scope, direct_allowed)
        per_unit.append((ref, unit_refs, direct_allowed, needed))
        if needed:
            all_unit_refs.extend(unit_refs)
            all_cites.extend(needed)
    if not all_cites:
        return {ref: direct_allowed for ref, _, direct_allowed, _ in per_unit}
    if scope.is_selection_target and len(per_unit) == 1:
        ref, unit_refs, direct_allowed, needed = per_unit[0]
        direct_allowed.update(_verify_carried_cites_for_group(core, rev, unit_refs, needed))
        return {ref: direct_allowed}
    carried = _carried_refs_for_units(core, rev, all_unit_refs, cites=all_cites)
    result: dict[str, set[str]] = {}
    for ref, unit_refs, direct_allowed, needed in per_unit:
        if needed:
            rem = set(needed)
            for u in unit_refs:
                if (found_cites := carried.get(u)) and (matched := found_cites & rem):
                    direct_allowed.update(matched)
                    rem -= matched
                    if not rem:
                        break
        result[ref] = direct_allowed
    return result


@dataclass(frozen=True, slots=True)
class _CarryContext:
    core: Core
    source_rev: Revision
    src_con: duckdb.DuckDBPyConnection | None
    carried: Mapping[str, str]
    source_discriminator: bool


def _public_rel_for_prefix(prefix: str, relations: Mapping[str, RelationDescriptor]) -> str:
    if prefix.startswith("_files__"):
        stripped = prefix[len("_files__") :]
        if stripped in relations:
            return stripped
    return prefix


def _query_parent_row(ctx: _CarryContext, rel_name: str, target_ref: str) -> dict[str, Any] | None:
    desc = ctx.source_rev.relations.get(rel_name)
    if desc is None:
        return None
    sql = f"SELECT * FROM {duckdb_ref(rel_name, desc)} WHERE unit_ref = {lit(target_ref)} LIMIT 1"
    if ctx.src_con is not None:
        with closing(ctx.src_con.cursor()) as cur:
            res = cur.execute(sql)
            found = res.fetchone()
            if found is None:
                return None
            return dict(zip([d[0] for d in res.description], found, strict=True))
    with ctx.core._read_cursor(ctx.source_rev, targets=[rel_name]) as con:
        res = con.execute(sql)
        found = res.fetchone()
        if found is None:
            return None
        return dict(zip([d[0] for d in (res.description or ())], found, strict=True))


def _fill_from_parent_row(
    ctx: _CarryContext,
    rel_name: str,
    target_ref: str,
    missing: Sequence[str],
    vals: dict[str, Any],
) -> None:
    parent = _query_parent_row(ctx, rel_name, target_ref)
    if parent is not None:
        for c in missing:
            if c in parent and not (ctx.source_discriminator and c == "source"):
                vals[c] = copy_value(parent[c])
    if "source" in ctx.carried and "source" not in vals:
        vals["source"] = rel_name


def _clip_t1_seconds(
    row: Mapping[str, Any],
    file_row: Mapping[str, Any] | None,
    clip: int,
    step_us: int,
) -> tuple[bool, Any]:
    if "t1" in row:
        return True, row["t1"]
    if file_row is not None and file_row.get("duration") is not None:
        dur_us = round(float(file_row["duration"]) * 1_000_000)
        t1_us = dur_us if clip == (dur_us - 1) // step_us else (clip + 1) * step_us
        return True, t1_us / 1_000_000.0
    return False, None


def _fill_file_unit_carried(
    ctx: _CarryContext,
    prefix: str,
    parsed: Any,
    row: Mapping[str, Any],
    missing: Sequence[str],
    vals: dict[str, Any],
) -> None:
    pub = _public_rel_for_prefix(prefix, ctx.source_rev.relations)
    needs_file = (
        any(c not in ("page", "clip_step", "clip_t0", "clip_t1", "unit_id", "source") for c in missing)
        or ("clip_t1" in missing and "t1" not in row)
    )
    file_row = _query_parent_row(ctx, pub, parsed.file_ref) if needs_file else None
    computed: dict[str, Any] = {"source": pub}
    if file_row is not None and "file" in file_row:
        computed["file"] = file_row["file"]
    if parsed.page is not None:
        computed["page"] = parsed.page
    if parsed.clip is not None and parsed.step_us is not None:
        computed["clip_step"] = parsed.step_us / 1_000_000.0
        computed["clip_t0"] = row["t0"] if "t0" in row else (parsed.clip * parsed.step_us) / 1_000_000.0
        has_t1, clip_t1 = _clip_t1_seconds(row, file_row, parsed.clip, parsed.step_us)
        if has_t1:
            computed["clip_t1"] = clip_t1
    if parsed.plugin_id is not None:
        computed["unit_id"] = parsed.plugin_id
    for c in missing:
        if c in computed:
            vals[c] = computed[c]
        elif file_row is not None and c in file_row:
            vals[c] = copy_value(file_row[c])


def _fill_derived_unit_carried(
    ctx: _CarryContext,
    parent_ref: str,
    computed: Mapping[str, Any],
    missing: Sequence[str],
    vals: dict[str, Any],
) -> None:
    for c in missing:
        if c in computed:
            vals[c] = computed[c]
    rem = [c for c in ctx.carried if c not in vals]
    if rem:
        p_rel = _public_rel_for_prefix(parent_ref.partition(":")[0], ctx.source_rev.relations)
        _fill_from_parent_row(ctx, p_rel, parent_ref, rem, vals)


def _resolve_carried_values(
    core: Core,
    source_rev: Revision,
    src_con: duckdb.DuckDBPyConnection | None,
    ref: str,
    row: Mapping[str, Any],
    carried: Mapping[str, str],
    *,
    source_discriminator: bool = False,
) -> dict[str, Any]:
    """Extract carried key columns for `ref`, hydrating parent and splitter keys when absent from `row`."""
    if not carried:
        return {}
    if not source_discriminator and all(c in row for c in carried):
        return {c: copy_value(row[c]) for c in carried}

    vals: dict[str, Any] = {
        c: copy_value(row[c])
        for c in carried
        if c in row and not (source_discriminator and c == "source")
    }
    missing = [c for c in carried if c not in vals]
    ctx = _CarryContext(core, source_rev, src_con, carried, source_discriminator)

    chunk = parse_chunk(ref)
    region = parse_region(ref) if chunk is None else None
    if chunk is not None:
        computed: dict[str, Any] = {
            "chunk_field": chunk.field,
            "char_start": chunk.start,
            "char_end": chunk.end,
        }
        _fill_derived_unit_carried(ctx, chunk.parent_ref, computed, missing, vals)
    elif region is not None:
        computed = {"page": region.page} if region.page is not None else {}
        if region.tag == "t":
            computed = {"clip_t0": row.get("t0"), "clip_t1": row.get("t1")}
        _fill_derived_unit_carried(ctx, region.parent_ref, computed, missing, vals)
    else:
        prefix = ref.partition(":")[0]
        parsed = parse_file_unit(prefix, ref)
        if parsed is not None:
            _fill_file_unit_carried(ctx, prefix, parsed, row, missing, vals)
        else:
            _fill_from_parent_row(ctx, prefix, ref, missing, vals)

    still_missing = [c for c in carried if c not in vals]
    if still_missing:
        raise LaceleafError("invalid_argument", f"carried column(s) {still_missing} missing from source")
    return vals


def _pinned_context(core: Core, over: str | SelectionLike):
    if not isinstance(over, str):
        rev = getattr(over, "rev", None)
        if rev is None:
            rev = getattr(getattr(over, "handle", None), "rev", None)
        if rev is None:
            raise LaceleafError("invalid_argument", "pinned selection must carry a catalog revision on .rev or .handle.rev")
        return nullcontext(rev)
    return core.catalog.read()
