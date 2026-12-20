"""Compute and compare run input fingerprints."""
from __future__ import annotations

from collections.abc import Callable, Collection, Mapping

import duckdb

from ..core.engine import Core, InputPin, duckdb_ref, public_kind, refresh_order
from ..schema import digest, lit
from ..storage.catalog import RelationDescriptor, Revision
from ..storage.refs import parse_chunk, parse_file_unit, parse_region
from .inputs import RowData


def _using_sig_for(ref: str, sides: Mapping[str, list[RowData]], using_sigs: Mapping[str, str] | None) -> str:
    if using_sigs is not None and ref in using_sigs:
        return using_sigs[ref]
    return digest(sides, size=16) if sides else ""


def _has_live_file_path(relations: Mapping[str, RelationDescriptor], ref: str) -> bool:
    """True when `ref` belongs to a file collection or a derived layer carrying a live-resolved file path."""
    owner, sep, _ = ref.partition(":")
    if not sep:
        return False
    if owner.startswith("_files__"):
        return True
    seen: set[str] = set()
    stack = [owner]
    while stack:
        name = stack.pop()
        if name in seen:
            continue
        seen.add(name)
        desc = relations.get(name)
        if desc is None:
            continue
        if desc.policy == "files" or public_kind(desc) == "collection":
            return True
        if desc.policy == "view":
            stack.extend(desc.dependencies)
            continue
        if desc.policy == "derived":
            sk = desc.meta.get("source_keys")
            carries_file = isinstance(sk, (list, tuple)) and any(
                (isinstance(k, (list, tuple)) and k and k[0] == "file") or k == "file" for k in sk
            )
            if not carries_file:
                continue
            raw_sources = desc.meta.get("sources")
            deps = [str(s) for s in raw_sources] if isinstance(raw_sources, list) else list(desc.dependencies)
            stack.extend(deps)
    return False


_FILE_COLLECTION_VOLATILE_COLS: frozenset[str] = frozenset({"file", "blob"})


def _is_file_collection_ref(relations: Mapping[str, RelationDescriptor], ref: str) -> bool:
    """True when `ref` belongs directly to a file collection (backed by `_files__*` or policy='files')."""
    owner, sep, _ = ref.partition(":")
    if not sep:
        return False
    if owner.startswith("_files__"):
        return True
    desc = relations.get(owner)
    return desc is not None and (desc.policy == "files" or public_kind(desc) == "collection")


def _volatile_sig_cols(relations: Mapping[str, RelationDescriptor], ref: str) -> frozenset[str]:
    """Row columns that may change across path/extension moves without changing unit identity, bytes, or MIME."""
    if _is_file_collection_ref(relations, ref):
        return _FILE_COLLECTION_VOLATILE_COLS
    if _has_live_file_path(relations, ref):
        return frozenset({"file"})
    return frozenset()


def _resolve_file_home(
    relations: Mapping[str, RelationDescriptor],
    owner: str,
) -> tuple[str, RelationDescriptor] | None:
    raw_desc = relations.get(owner)
    pub = (
        str(raw_desc.meta["public_name"])
        if raw_desc is not None and isinstance(raw_desc.meta.get("public_name"), str)
        else owner[len("_files__") :]
    )
    pub_desc = relations.get(pub)
    if pub_desc is not None and public_kind(pub_desc) == "collection":
        return pub, pub_desc
    if raw_desc is not None:
        return owner, raw_desc
    return None


def _fetch_home_row(
    core: Core,
    rev: Revision,
    con: duckdb.DuckDBPyConnection | Callable[[], duckdb.DuckDBPyConnection] | None,
    home_name: str,
    home_desc: RelationDescriptor,
    ref: str,
) -> RowData | None:
    sql = f"SELECT * FROM {duckdb_ref(home_name, home_desc)} WHERE unit_ref = {lit(ref)} LIMIT 1"
    active_con = con() if callable(con) else con
    if active_con is not None:
        cur = active_con.execute(sql)
        found = cur.fetchone()
        if found is None:
            return None
        return dict(zip([d[0] for d in cur.description], found, strict=True))
    targets = [home_name] if home_name in rev.relations else None
    with core._read_cursor(rev, targets=targets) as read_con:
        cur = read_con.execute(sql)
        found = cur.fetchone()
        if found is None:
            return None
        return dict(zip([d[0] for d in (cur.description or ())], found, strict=True))


def _hydrate_sig_row(
    core: Core,
    rev: Revision,
    con: duckdb.DuckDBPyConnection | Callable[[], duckdb.DuckDBPyConnection] | None,
    ref: str,
    row: RowData,
) -> RowData:
    """Fill missing columns of `ref`'s owning home relation so narrow projections (e.g. `SELECT unit_ref FROM <view>`)
    hash identically to the full home row while preserving any overridden or extra projected columns."""
    owner, sep, _ = ref.partition(":")
    if not sep or owner == "_group" or parse_chunk(ref) is not None or parse_region(ref) is not None:
        return row
    relations = rev.relations
    home: tuple[str, RelationDescriptor] | None = None
    if owner.startswith("_files__"):
        parsed = parse_file_unit(owner, ref)
        if parsed is not None and parsed.page is not None:
            return {**row, "page": parsed.page} if "page" not in row else row
        if parsed is not None and parsed.clip is None and parsed.plugin_kind is None:
            home = _resolve_file_home(relations, owner)
    else:
        desc = relations.get(owner)
        if desc is not None and desc.policy != "view":
            home = (owner, desc)
    if home is None or all(c in row for c, _ in home[1].schema):
        return row
    home_row = _fetch_home_row(core, rev, con, home[0], home[1], ref)
    return {**home_row, **row} if home_row is not None else row


def _unit_sig(
    code: str,
    row: RowData,
    sides: Mapping[str, list[RowData]],
    unit_using_sig: str,
    *,
    ignore_cols: Collection[str] = (),
) -> str:
    skip = set(ignore_cols)
    sig_row = {k: v for k, v in row.items() if k not in skip} if skip and any(k in row for k in skip) else row
    return digest(code, sig_row, sides, unit_using_sig, size=32)


def _hydrated_unit_sig(
    core: Core,
    rev: Revision,
    con: duckdb.DuckDBPyConnection | Callable[[], duckdb.DuckDBPyConnection] | None,
    code: str,
    ref: str,
    row: RowData,
    sides: Mapping[str, list[RowData]],
    unit_using_sig: str,
) -> str:
    sig_row = _hydrate_sig_row(core, rev, con, ref, row)
    return _unit_sig(
        code,
        sig_row,
        sides,
        unit_using_sig,
        ignore_cols=_volatile_sig_cols(rev.relations, ref),
    )


def _view_definitions(rev: Revision, pin: InputPin) -> dict[str, str]:
    relations = rev.relations
    definitions = {}
    for name in (*pin.sources, *pin.references):
        desc = relations.get(name)
        if desc is not None and desc.policy == "view":
            for dep in refresh_order(relations, name):
                relation = relations[dep]
                if relation.policy == "view":
                    definitions[dep] = digest(relation.schema, relation.dependencies, relation.meta["sql"], size=32)
    return definitions
