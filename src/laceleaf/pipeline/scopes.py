"""Scopes: which units of a shared per-unit layer each owner brought up to date.

A run over a durable selection records the source units it selected under its owner: `ns:<project>` for a
recipe stage, `sql:<key>` for an ordinary run over a saved view or over SQL that reads one. Ad hoc runs into a
scoped layer add to the `adhoc` owner, so what they made stays. A unit leaves the layer only when it leaves the
selection of the owner that refreshes and no other owner still holds it, so refreshing one project never removes
a sibling project's rows.

The layer's catalog meta holds O(1) owner descriptors `{"scopes": {owner: {"sql": live SQL or None}}}` while
per-entity membership lives in the internal keyed Parquet table `_scopes__<layer>` with keys
`(scope_kind, owner, entity)` (`scope_kind` is `'layer'` for layer owners and `'stage'` for published recipe
stages). An entity is a `unit_ref` without its version, so an edited row stays in its scope.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import pyarrow as pa
import pyarrow.compute as pc

from ..core.engine import _ROW_DELETED, _ROW_HASH, _ROW_SEQ, MAX_PARTS, Core, duckdb_ref
from ..core.scan import dedup_keyed_sql
from ..errors import LaceleafError
from ..schema import lit, q
from ..storage.catalog import JsonValue, RelationDescriptor, Transaction
from ..storage.refs import ENTITY_SQL
from ..storage.status_sql import not_removed_sql

if TYPE_CHECKING:
    import duckdb

    from .plan import RunSpec

ADHOC: str = "adhoc"
META: str = "scopes"
KIND_LAYER: str = "layer"
KIND_STAGE: str = "stage"
SCOPES_SCHEMA: tuple[tuple[str, str], ...] = (
    ("scope_kind", "VARCHAR"),
    ("owner", "VARCHAR"),
    ("entity", "VARCHAR"),
)
SCOPES_KEYS: tuple[str, ...] = ("scope_kind", "owner", "entity")
_E: str = ENTITY_SQL.format("unit_ref")


def scopes_backing_name(into: str) -> str:
    return f"_scopes__{into}"


def _check_scopes_ownership(relations: Mapping[str, RelationDescriptor], into: str) -> None:
    """Refuse an occupied `_scopes__<into>` name unless owned by `into`."""
    backing = scopes_backing_name(into)
    backing_low = backing.lower()
    for rel_name, desc in relations.items():
        if rel_name.lower() == backing_low and (
            rel_name != backing or desc.policy != "keyed" or desc.meta.get("scopes_for") != into
        ):
            raise LaceleafError(
                "name_collision",
                f"cannot publish {into!r}: internal scopes name {rel_name!r} is already used by another relation",
            )


@dataclass(frozen=True, slots=True)
class ScopeDelta:
    """Precomputed delta for `_scopes__<into>` (added and tombstoned rows), written once per run in `flush()`."""

    into: str
    delta_table: pa.Table | None
    ensure_table: bool = True
    meta_scopes: dict[str, dict[str, Any]] | None = None


def split_delta_table(delta_table: pa.Table | None) -> tuple[pa.Table | None, pa.Table | None]:
    """Split a delta table into `(additions, tombstones)` via vectorized Arrow filtering."""
    if delta_table is None or delta_table.num_rows == 0:
        return None, None
    deleted_col = delta_table.column(_ROW_DELETED)
    adds = delta_table.filter(pc.invert(deleted_col))
    dels = delta_table.filter(deleted_col)
    return (adds if adds.num_rows > 0 else None), (dels if dels.num_rows > 0 else None)


def records(desc: RelationDescriptor | None) -> dict[str, dict[str, Any]]:
    """A per-unit layer's O(1) scope descriptors, by owner (a selection tool's layer keeps none)."""
    if desc is None or desc.meta.get("selection"):
        return {}
    found = desc.meta.get(META)
    if not isinstance(found, Mapping):
        return {}
    return {str(k): dict(v) for k, v in found.items() if isinstance(v, Mapping)}


def _delta_query(
    backing: str,
    has_backing: bool,
    items: Sequence[tuple[str, str, str, bool]],
) -> str:
    """SQL computing `(scope_kind, owner, entity, _laceleaf_deleted)` delta rows against `main."_scopes__<into>"`."""
    ctes: list[str] = []
    selects: list[str] = []
    backing_ref = f"main.{q(backing)}"
    for i, (kind, owner, desired_sql, additive) in enumerate(items):
        if not has_backing:
            selects.append(
                f"SELECT {lit(kind)}::VARCHAR AS scope_kind, {lit(owner)}::VARCHAR AS owner, "
                f"entity::VARCHAR AS entity, FALSE AS {_ROW_DELETED} FROM ({desired_sql})"
            )
            continue
        w, h = f"_w{i}", f"_h{i}"
        ctes.append(f"{w} AS MATERIALIZED ({desired_sql})")
        ctes.append(
            f"{h} AS MATERIALIZED (SELECT entity FROM {backing_ref} "
            f"WHERE scope_kind = {lit(kind)} AND owner = {lit(owner)})"
        )
        selects.append(
            f"SELECT {lit(kind)}::VARCHAR AS scope_kind, {lit(owner)}::VARCHAR AS owner, "
            f"entity::VARCHAR AS entity, FALSE AS {_ROW_DELETED} "
            f"FROM (SELECT entity FROM {w} EXCEPT SELECT entity FROM {h})"
        )
        if not additive:
            selects.append(
                f"SELECT {lit(kind)}::VARCHAR AS scope_kind, {lit(owner)}::VARCHAR AS owner, "
                f"entity::VARCHAR AS entity, TRUE AS {_ROW_DELETED} "
                f"FROM (SELECT entity FROM {h} EXCEPT SELECT entity FROM {w})"
            )
    sep = " UNION " if (not has_backing and len(selects) > 1) else " UNION ALL "
    body = sep.join(selects)
    return f"WITH {', '.join(ctes)} {body}" if ctes else body


def prepare_layer_update(spec: RunSpec, desc: RelationDescriptor | None) -> ScopeDelta | None:
    """Compute the O(1) catalog scope metadata and DuckDB entity delta for a layer run; None when nothing changes."""
    old = records(desc)
    if spec.selection or (spec.scope is None and not old) or spec.into is None:
        return None
    _check_scopes_ownership(spec.relations, spec.into)
    owner, live = spec.scope or (ADHOC, None)
    backing = scopes_backing_name(spec.into)
    has_backing = backing in spec.relations
    if has_backing:
        spec.ensure_bound([backing])

    new_meta = dict(old)
    items: list[tuple[str, str, str, bool]] = []

    with closing(spec.con.cursor()) as cur:
        if not old and desc is not None and any(c == "input_unit_ref" for c, _ in desc.schema):
            desc_ref = duckdb_ref(desc.name, desc)
            has_made = cur.execute(
                f"SELECT 1 FROM {desc_ref} WHERE input_unit_ref IS NOT NULL LIMIT 1"
            ).fetchall()
            if has_made:
                new_meta[ADHOC] = {"sql": None}
                made_sql = (
                    f"SELECT DISTINCT {ENTITY_SQL.format('input_unit_ref')} AS entity "
                    f"FROM {desc_ref} WHERE input_unit_ref IS NOT NULL"
                )
                items.append((KIND_LAYER, ADHOC, made_sql, True))

        new_meta[owner] = {"sql": live}
        sel_entities_sql = f"SELECT DISTINCT {_E} AS entity FROM ({spec.sel_sql}) WHERE unit_ref IS NOT NULL"
        items.append((KIND_LAYER, owner, sel_entities_sql, owner == ADHOC))

        delta_tbl = cur.sql(_delta_query(backing, has_backing, items)).to_arrow_table()
    delta: pa.Table | None = delta_tbl if delta_tbl.num_rows > 0 else None

    meta_changed = new_meta != old
    if delta is None and not meta_changed and has_backing:
        return None
    return ScopeDelta(
        into=spec.into,
        delta_table=delta,
        ensure_table=True,
        meta_scopes=new_meta if meta_changed else None,
    )


def compute_stage_delta(
    con: duckdb.DuckDBPyConnection,
    into: str,
    owner: str,
    desired_entities_sql: str,
    *,
    has_backing: bool,
) -> pa.Table | None:
    """Compute the DuckDB delta for a published stage scope `(scope_kind='stage', owner)` on `into`."""
    backing = scopes_backing_name(into)
    sql = _delta_query(backing, has_backing, ((KIND_STAGE, owner, desired_entities_sql, False),))
    with closing(con.cursor()) as cur:
        delta_tbl = cur.sql(sql).to_arrow_table()
    return delta_tbl if delta_tbl.num_rows > 0 else None


def write_delta_tx(
    core: Core,
    tx: Transaction,
    into: str,
    delta_table: pa.Table | None,
    *,
    ensure_table: bool = True,
    target_meta: Mapping[str, JsonValue] | None = None,
) -> bool:
    """Write a precomputed `(scope_kind, owner, entity, _laceleaf_deleted)` delta to `_scopes__<into>` in `tx`."""
    _check_scopes_ownership(tx.relations, into)
    backing = scopes_backing_name(into)
    existing = tx.relations.get(backing)
    parts: tuple[str, ...] = () if existing is None else existing.parts
    has_rows = delta_table is not None and delta_table.num_rows > 0
    tmeta = target_meta or {}
    backing_meta: dict[str, JsonValue] = {"internal": True, "scopes_for": into}
    if tmeta.get("recipe_layer") or (existing is not None and existing.meta.get("recipe_layer")):
        backing_meta["recipe_layer"] = True

    if not has_rows:
        if existing is not None and existing.schema == SCOPES_SCHEMA and existing.meta == backing_meta:
            return False
        if existing is None and not ensure_table:
            return False
        tx.set_relation(
            RelationDescriptor(
                name=backing,
                schema=SCOPES_SCHEMA,
                policy="keyed",
                parts=parts,
                keys=SCOPES_KEYS,
                meta=backing_meta,
            )
        )
        return True

    assert delta_table is not None
    part_seq = next(iter(tx.allocate_ids(f"part_seq:{backing}", 1)))
    id_range = tx.allocate_ids(f"row:{backing}", delta_table.num_rows)
    start_id = id_range.start
    with core._parquet_cursor() as con:
        con.register("_laceleaf_scope_delta", delta_table)
        try:
            rows = con.sql(
                f"SELECT {lit(backing + ':')} || ({start_id}::BIGINT + row_number() OVER () - 1)::VARCHAR || '.0' AS unit_ref, "
                "scope_kind::VARCHAR AS scope_kind, "
                "owner::VARCHAR AS owner, "
                "entity::VARCHAR AS entity, "
                f"''::VARCHAR AS {_ROW_HASH}, "
                f"{part_seq}::BIGINT AS {_ROW_SEQ}, "
                f"{_ROW_DELETED}::BOOLEAN AS {_ROW_DELETED} "
                "FROM _laceleaf_scope_delta"
            )
            promoted, _ = core._stream_part(backing, rows)
        finally:
            con.unregister("_laceleaf_scope_delta")
    if len(parts) + 1 > MAX_PARTS:
        all_parts = (*parts, promoted)
        try:
            parts = core._compact_keyed_parts(backing, SCOPES_SCHEMA, SCOPES_KEYS, all_parts, part_seq)
        finally:
            core._discard_unpublished(promoted)
    else:
        parts = (*parts, promoted)
    tx.set_relation(
        RelationDescriptor(
            name=backing,
            schema=SCOPES_SCHEMA,
            policy="keyed",
            parts=parts,
            keys=SCOPES_KEYS,
            meta=backing_meta,
        )
    )
    return True


def tombstone_scope_tx(
    core: Core,
    tx: Transaction,
    into: str,
    *,
    scope_kind: str,
    owner: str,
) -> bool:
    """Tombstone all live rows for `(scope_kind, owner)` in `_scopes__<into>`, returning True if any changed."""
    backing = scopes_backing_name(into)
    existing = tx.relations.get(backing)
    if existing is None or not existing.parts:
        return False
    with core._parquet_cursor() as con:
        src = dedup_keyed_sql(core.data_dir, existing.parts, existing.keys)
        delta = con.sql(
            f"SELECT scope_kind::VARCHAR AS scope_kind, owner::VARCHAR AS owner, "
            f"entity::VARCHAR AS entity, TRUE AS {_ROW_DELETED} "
            f"FROM {src} WHERE scope_kind = {lit(scope_kind)} AND owner = {lit(owner)}"
        ).to_arrow_table()
    if delta.num_rows == 0:
        return False
    target_desc = tx.relations.get(into)
    return write_delta_tx(
        core,
        tx,
        into,
        delta,
        ensure_table=False,
        target_meta=(target_desc.meta if target_desc is not None else {}),
    )


def removed_sql(spec: RunSpec) -> str:
    """The entities leaving this run's scope that no other owner still holds: the layer units the run removes.
    A selection tool's layer removes each group whose latest status is not already removed (whether it
    succeeded, failed, or waited) when no call of this run makes it; `unit_ref` is that status row's group ref."""
    if spec.selection:
        from .plan import status_sql

        assert spec.into is not None and spec.sel_table is not None
        latest = (f"SELECT {_E} AS e, unit_ref, state FROM ({status_sql(spec, spec.into)}) "
                  f"QUALIFY row_number() OVER (PARTITION BY {_E} ORDER BY seq DESC) = 1")
        return (f"SELECT e, unit_ref FROM ({latest}) WHERE {not_removed_sql()} "
                f"AND e NOT IN (SELECT {_E} FROM {spec.sel_table})")
    if spec.scope is None or spec.into is None:
        return "SELECT NULL::VARCHAR AS e WHERE false"
    owner = spec.scope[0]
    scope = records(spec.layer(spec.into)).get(owner)
    backing = scopes_backing_name(spec.into)
    backing_desc = spec.relations.get(backing)
    if (
        scope is None
        or backing_desc is None
        or backing_desc.policy != "keyed"
        or backing_desc.meta.get("scopes_for") != spec.into
    ):
        return "SELECT NULL::VARCHAR AS e WHERE false"
    spec.ensure_bound([backing])
    backing_ref = f"main.{q(backing)}"
    return (
        f"SELECT s.entity AS e FROM {backing_ref} s "
        f"WHERE s.scope_kind = {lit(KIND_LAYER)} AND s.owner = {lit(owner)} "
        f"AND s.entity NOT IN (SELECT {_E} FROM ({spec.sel_sql}) WHERE unit_ref IS NOT NULL) "
        f"AND NOT EXISTS ("
        f"SELECT 1 FROM {backing_ref} o "
        f"WHERE o.scope_kind = {lit(KIND_LAYER)} AND o.owner <> {lit(owner)} AND o.entity = s.entity"
        f")"
    )


def removed(spec: RunSpec) -> int:
    """How many units of this run's scope have left its selection and are held by no other owner (`to_remove`)."""
    if (spec.scope is None and not spec.selection) or spec.into is None or spec.layer(spec.into) is None:
        return 0
    row = spec.con.execute(f"SELECT count(*) FROM ({removed_sql(spec)})").fetchone()
    return int(row[0]) if row else 0
