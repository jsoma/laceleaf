"""Warm dependency probing, SQL AST schema qualification, and per-Core dependency caching."""
from __future__ import annotations

import json
import weakref
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

import duckdb

from .. import duck
from .. import offline as offline_mod
from ..citations import sql as citations_sql
from ..errors import LaceleafError
from ..schema import lit, q
from ..storage import sqldeps
from ..storage.catalog import RelationDescriptor, Revision
from ..storage.graph import (
    PROJECTS_REGISTRY_NAME,
    duckdb_schema,
    evidence_name,
    evidence_owner,
    project_search_chain,
    relation_duckdb_parts,
)
from ..storage.row_types import _is_meta_descriptor, _validate_single_select, _visible_schema
from .scan import _close_quietly, _has_attach_errors, _read_att_key, _snapshot_rev, install_sql_helpers

if TYPE_CHECKING:
    from .engine import Core


_DEP_CACHE_MAX: int = 1024
_EV_STUB_DEFS: str = '"result_ref" VARCHAR, "label" VARCHAR, "cite" VARCHAR'


def _dep_stub_sig(name: str, desc: RelationDescriptor) -> tuple[str, str, tuple[tuple[str, str], ...], bool]:
    p, local = relation_duckdb_parts(name, desc)
    cols = desc.schema if desc.policy == "view" else _visible_schema(desc)
    return (duckdb_schema(p), local, cols, (not name.startswith("_laceleaf")) and desc.policy != "view" and bool(desc.cite_columns))


@dataclass(slots=True, weakref_slot=True)
class _DepAux:
    """Auxiliary per-Core state for warm dependency probing and cross-project cache lookups."""

    con: duckdb.DuckDBPyConnection | None = None
    last_rels: dict[str, RelationDescriptor] | None = None
    by_key: dict[tuple[str, str], str] | None = None
    bound_keys: dict[tuple[str, str], tuple[str, str]] | None = None
    stubs_count: int = 0
    oid_map: dict[int, tuple[str, str]] | None = None
    base_refobjids: frozenset[int] = frozenset()
    search_path: str = "main"
    by_sql: dict[str, set[str | None]] = field(default_factory=dict)
    last_probe_has_cte: bool = False
    dep_att_key: tuple[Any, ...] | None = None
    attached_bound_keys: dict[tuple[str, str], tuple[str, str]] = field(default_factory=dict)

    def reset_conn(self) -> None:
        self.con = None
        self.last_rels = None
        self.by_key = None
        self.bound_keys = None
        self.stubs_count = 0
        self.oid_map = None
        self.base_refobjids = frozenset()
        self.search_path = "main"
        self.last_probe_has_cte = False
        self.dep_att_key = None
        self.attached_bound_keys = {}


_DEP_AUX: weakref.WeakKeyDictionary[Core, _DepAux] = weakref.WeakKeyDictionary()
_DEP_AUX_BY_BOX: dict[int, weakref.ref[_DepAux]] = {}


def _drop_aux_box(box_id: int, _ref: object) -> None:
    _DEP_AUX_BY_BOX.pop(box_id, None)


def _get_dep_aux(core: Core) -> _DepAux:
    aux = _DEP_AUX.get(core)
    if aux is None:
        aux = _DepAux()
        _DEP_AUX[core] = aux
        box_id = id(core._dep_box)
        _DEP_AUX_BY_BOX[box_id] = weakref.ref(aux, partial(_drop_aux_box, box_id))
    return aux


def _live_schemas_and_keys(
    rels: Mapping[str, RelationDescriptor], chain_low: AbstractSet[str], *, need_keys: bool,
) -> tuple[set[str], dict[tuple[str, str], tuple[str, str]]]:
    pdesc = rels.get(PROJECTS_REGISTRY_NAME)
    raw_p = pdesc.meta.get("projects") if pdesc is not None else None
    live_schemas: set[str] = {duckdb_schema(str(p)) for p in raw_p} if isinstance(raw_p, dict) else set()
    live_keys: dict[tuple[str, str], tuple[str, str]] = {}
    if need_keys and "main" in chain_low:
        live_keys[("main", "citations")] = ("main", "citations")
    for rname, rdesc in rels.items():
        if _is_meta_descriptor(rname):
            continue
        rp, rlocal = relation_duckdb_parts(rname, rdesc)
        rsch = duckdb_schema(rp)
        live_schemas.add(rsch)
        if need_keys and rsch.lower() in chain_low:
            live_keys[(rsch.lower(), rlocal.lower())] = (rsch, rlocal)
            if not rname.startswith("_laceleaf") and rdesc.policy != "view" and rdesc.cite_columns:
                ev_local = evidence_name(rlocal)
                live_keys[(rsch.lower(), ev_local.lower())] = (rsch, ev_local)
    return live_schemas, live_keys


def _dep_cache_valid(
    rels: Mapping[str, RelationDescriptor], entry: tuple[Any, ...], project: str | None, cite_reg_name: str,
) -> bool:
    result, dep_sigs, shadow_keys, has_cite_reg = entry[:4]
    if result[5] and (cite_reg_name in rels) != has_cite_reg:
        return False
    if any((d := rels.get(n)) is None or _dep_stub_sig(n, d) != sig for n, sig in dep_sigs):
        return False
    if project is None:
        return True
    chain_proj = project_search_chain(project)[:-1]
    chain_low = {s.lower() for s in chain_proj}
    live_schemas, live_keys = _live_schemas_and_keys(rels, chain_low, need_keys=bool(shadow_keys))
    return all(s in live_schemas for s in chain_proj) and all(live_keys.get(k) == exp for k, exp in shadow_keys)


def _dep_cache_matches_project(
    rels: Mapping[str, RelationDescriptor], entry: tuple[Any, ...], project: str | None, cite_reg_name: str,
) -> tuple[tuple[tuple[str, str], tuple[str, str] | None], ...] | None:
    """Return `shadow_keys` if a cacheable entry from another project resolves identically under `project`."""
    if len(entry) < 5:
        return None
    result, dep_sigs, _old_shadow, has_cite_reg, unqual_resolved = entry
    if (result[5] and (cite_reg_name in rels) != has_cite_reg) or any(
        (d := rels.get(n)) is None or _dep_stub_sig(n, d) != sig for n, sig in dep_sigs
    ):
        return None
    chain = project_search_chain(project)
    chain_proj = chain[:-1]
    if not chain_proj and not unqual_resolved:
        return ()
    live_schemas, live_keys = _live_schemas_and_keys(rels, {s.lower() for s in chain}, need_keys=bool(unqual_resolved))
    if (chain_proj and not all(s in live_schemas for s in chain_proj)) or any(
        expected is None or next((m for s in chain if (m := live_keys.get((s.lower(), u))) is not None), None) != expected
        for u, expected in unqual_resolved
    ):
        return None
    return tuple(((s.lower(), u), live_keys.get((s.lower(), u))) for u, _ in unqual_resolved for s in chain_proj)


@dataclass(slots=True)
class _AstQualifier:
    chain: Sequence[str]
    bound_keys: Mapping[tuple[str, str], tuple[str, str]]
    cacheable: bool = True
    mutated: bool = False
    unqualified: list[str] = field(default_factory=list)
    cte_names: set[str] = field(default_factory=set)
    referenced_tables: set[str] = field(default_factory=set)

    def _qualify_base_table(self, node: dict[str, Any]) -> None:
        tname = node.get("table_name")
        if not isinstance(tname, str) or not tname:
            return
        low = tname.lower()
        if node.get("catalog_name"):
            self.cacheable = False
        elif node.get("schema_name"):
            self.referenced_tables.add(low)
            if (str(node["schema_name"]).lower(), low) not in self.bound_keys:
                self.cacheable = False
        else:
            self.referenced_tables.add(low)
            self.unqualified.append(low)
            for sch in self.chain:
                match = self.bound_keys.get((sch.lower(), low))
                if match is not None:
                    actual_sch, actual_tbl = match
                    node["schema_name"] = actual_sch
                    node["table_name"] = actual_tbl
                    node["qualified_name"] = {"path": [actual_sch, actual_tbl]}
                    self.mutated = True
                    return
            self.cacheable = False

    def qualify(self, statements: Any) -> None:
        for node, scope in sqldeps.walk_sql(statements, {}):
            self.cte_names.update(entry["key"].lower() for entry in sqldeps.cte_entries(node))
            if node["type"] in ("TABLE_FUNCTION", "RECURSIVE_CTE_NODE"):
                self.cacheable = False
            elif node["type"] == "BASE_TABLE" and sqldeps.table_cte(node, scope) is None:
                self._qualify_base_table(node)


def _qualify_view_sql_ast(
    con: duckdb.DuckDBPyConnection,
    sql: str,
    *,
    project: str | None,
    bound_keys: Mapping[tuple[str, str], tuple[str, str]],
) -> tuple[str, bool, tuple[str, ...], bool]:
    """Schema-qualify unqualified table refs via DuckDB's SQL AST; return `(sql, cacheable, unqualified, has_cte)`."""
    ast = sqldeps.parse_sql(sql, con)
    if ast.get("error"):
        return sql, False, (), False
    qualifier = _AstQualifier(project_search_chain(project), bound_keys)
    qualifier.qualify(ast["statements"])
    if qualifier.cte_names & qualifier.referenced_tables:
        qualifier.cacheable = False
    if qualifier.mutated:
        out_row = con.execute("SELECT json_deserialize_sql(?)", [json.dumps(ast)]).fetchone()
        assert out_row is not None
        qualified = str(out_row[0])
    else:
        qualified = sql
    return qualified, qualifier.cacheable, tuple(dict.fromkeys(qualifier.unqualified)), bool(qualifier.cte_names)


def qualify_view_sql(
    con: duckdb.DuckDBPyConnection,
    sql: str,
    *,
    project: str | None,
    bound_keys: Mapping[tuple[str, str], tuple[str, str]],
) -> tuple[str, bool, tuple[str, ...]]:
    """Schema-qualify unqualified table refs via DuckDB's SQL AST; also return cacheability and unqualified names."""
    qualified, cacheable, unqualified, _ = _qualify_view_sql_ast(
        con, sql, project=project, bound_keys=bound_keys
    )
    return qualified, cacheable, unqualified


def _dep_aux_fast_hit(
    core: Core,
    con: duckdb.DuckDBPyConnection,
    rels: Mapping[str, RelationDescriptor],
    cur_stubs: dict[str, tuple[str, str, tuple[tuple[str, str], ...], bool]],
    cur_schemas: set[str],
    attach_rev: Revision | None,
) -> tuple[_DepAux | None, tuple[dict[tuple[str, str], str], dict[tuple[str, str], tuple[str, str]]] | None]:
    if not (con is core._dep_box[0] and cur_stubs is core._dep_stubs and cur_schemas is core._dep_schemas):
        return None, None
    aux = _get_dep_aux(core)
    if aux.con is not con:
        aux.reset_conn()
        aux.con = con
        aux.base_refobjids = frozenset(
            int(r) for (r,) in con.execute("SELECT DISTINCT refobjid FROM duckdb_dependencies()").fetchall()
        )
        return aux, None
    if attach_rev is not None:
        return aux, None
    if (
        aux.last_rels is not None
        and aux.by_key is not None
        and aux.bound_keys is not None
        and len(cur_stubs) == aux.stubs_count
        and rels == aux.last_rels
    ):
        return aux, (aux.by_key, aux.bound_keys)
    return aux, None


def _bind_dep_attached(
    core: Core,
    con: duckdb.DuckDBPyConnection,
    attach_rev: Revision,
    want_schemas: AbstractSet[str],
    aux: _DepAux | None,
) -> None:
    from ..sources import attach

    with offline_mod.offline_scope(core.offline):
        attach.bind_attached(core, con, attach_rev)
    if aux is None:
        return
    aux.base_refobjids = frozenset(
        int(r) for (r,) in con.execute("SELECT DISTINCT refobjid FROM duckdb_dependencies()").fetchall()
    )
    want_low = {s.lower() for s in want_schemas}
    att_keys: dict[tuple[str, str], tuple[str, str]] = {}
    st = attach._STATES.get(core)
    if st is not None and not (st.errors or st.offline_views):
        for alias, info in attach.attachments(core, attach_rev).items():
            if alias.lower() in want_low:
                continue
            for pub in st.reads.get(str(info["edition"]), ()):
                att_keys[(alias.lower(), str(pub).lower())] = (alias, str(pub))
    aux.attached_bound_keys = att_keys


_DepStubSig = tuple[str, str, tuple[tuple[str, str], ...], bool]


def _collect_dep_stub_targets(
    rels: Mapping[str, RelationDescriptor],
) -> tuple[set[str], dict[str, _DepStubSig], dict[tuple[str, str], str], dict[tuple[str, str], tuple[str, str]]]:
    pdesc = rels.get(PROJECTS_REGISTRY_NAME)
    raw_p = pdesc.meta.get("projects") if pdesc is not None else None
    want_schemas: set[str] = {"main", "_laceleaf"} | (
        {duckdb_schema(str(p)) for p in raw_p} if isinstance(raw_p, dict) else set()
    )
    want_stubs: dict[str, _DepStubSig] = {}
    by_key: dict[tuple[str, str], str] = {}
    bound_keys: dict[tuple[str, str], tuple[str, str]] = {("main", "citations"): ("main", "citations")}
    for name, desc in sorted(rels.items()):
        if _is_meta_descriptor(name):
            continue
        sig = _dep_stub_sig(name, desc)
        sch, local, _, has_ev = sig
        want_schemas.add(sch)
        want_stubs[name] = sig
        by_key[(sch.lower(), local.lower())] = name
        bound_keys[(sch.lower(), local.lower())] = (sch, local)
        if has_ev:
            ev_local = evidence_name(local)
            bound_keys[(sch.lower(), ev_local.lower())] = (sch, ev_local)
    return want_schemas, want_stubs, by_key, bound_keys


def _reconcile_dep_schemas_and_drops(
    con: duckdb.DuckDBPyConnection,
    want_stubs: Mapping[str, _DepStubSig],
    want_schemas: AbstractSet[str],
    cur_stubs: dict[str, _DepStubSig],
    cur_schemas: set[str],
) -> None:
    for name, old_sig in list(cur_stubs.items()):
        if want_stubs.get(name) != old_sig:
            os_sch, ol, _, oev = old_sig
            con.execute(f"DROP TABLE IF EXISTS {q(os_sch)}.{q(ol)}")
            if oev:
                con.execute(f"DROP TABLE IF EXISTS {q(os_sch)}.{q(evidence_name(ol))}")
            del cur_stubs[name]
    for sch in sorted(cur_schemas - want_schemas):
        con.execute(f"DROP SCHEMA IF EXISTS {q(sch)} CASCADE")
    for sch in sorted(want_schemas - cur_schemas):
        con.execute(f"CREATE SCHEMA IF NOT EXISTS {q(sch)}")
    cur_schemas.clear()
    cur_schemas.update(want_schemas)


def _create_missing_dep_stubs(
    con: duckdb.DuckDBPyConnection,
    want_stubs: Mapping[str, _DepStubSig],
    cur_stubs: dict[str, _DepStubSig],
) -> bool:
    created = False
    for name, sig in want_stubs.items():
        if cur_stubs.get(name) != sig:
            sch, local, cols, has_ev = sig
            con.execute(f"CREATE TABLE {q(sch)}.{q(local)} ({', '.join(f'{q(c)} {t}' for c, t in cols)})")
            if has_ev:
                con.execute(f"CREATE TABLE {q(sch)}.{q(evidence_name(local))} ({_EV_STUB_DEFS})")
            cur_stubs[name] = sig
            created = True
    return created


def _refresh_dep_aux(
    con: duckdb.DuckDBPyConnection,
    aux: _DepAux,
    rels: Mapping[str, RelationDescriptor],
    by_key: dict[tuple[str, str], str],
    bound_keys: dict[tuple[str, str], tuple[str, str]],
    stubs_count: int,
    *,
    created_tables: bool,
) -> None:
    aux.last_rels, aux.by_key, aux.bound_keys, aux.stubs_count = dict(rels), by_key, bound_keys, stubs_count
    if created_tables or aux.oid_map is None:
        aux.oid_map = {
            int(oid): (str(s).lower(), str(t).lower())
            for oid, s, t in con.execute(
                "SELECT table_oid, schema_name, table_name FROM duckdb_tables() "
                "WHERE NOT internal AND database_name = current_database()"
            ).fetchall()
        }


def sync_dep_stubs(
    core: Core,
    con: duckdb.DuckDBPyConnection,
    rels: Mapping[str, RelationDescriptor],
    cur_stubs: dict[str, tuple[str, str, tuple[tuple[str, str], ...], bool]],
    cur_schemas: set[str],
    attach_rev: Revision | None = None,
    *, sql: str | None = None,
) -> tuple[dict[tuple[str, str], str], dict[tuple[str, str], tuple[str, str]]]:
    aux, fast = _dep_aux_fast_hit(core, con, rels, cur_stubs, cur_schemas, attach_rev)
    # Only bind tables named in the query. Match all projects to preserve shadowing.
    # Dynamic table functions and attachments need the complete catalog.
    refs = sqldeps.sql_relation_refs(sql, static_only=True) if sql is not None and attach_rev is None else None
    needed = None
    if refs is not None:
        needed = {local.lower() for _, _, local in refs}
        needed.update(owner for local in list(needed) if (owner := evidence_owner(local)) is not None)
    if fast is not None:
        by_key, _ = fast
        if all(name in cur_stubs for (_, local), name in by_key.items() if needed is None or local in needed):
            return fast

    want_schemas, want_stubs, by_key, bound_keys = _collect_dep_stub_targets(rels)
    _reconcile_dep_schemas_and_drops(con, want_stubs, want_schemas, cur_stubs, cur_schemas)
    if attach_rev is not None:
        _bind_dep_attached(core, con, attach_rev, want_schemas, aux)
    if aux is not None and aux.attached_bound_keys:
        for k, v in aux.attached_bound_keys.items():
            bound_keys.setdefault(k, v)
    if needed is not None:
        want_stubs = {n: sig for n, sig in want_stubs.items() if sig[1].lower() in needed}
    created_tables = _create_missing_dep_stubs(con, want_stubs, cur_stubs)
    if aux is not None:
        _refresh_dep_aux(con, aux, rels, by_key, bound_keys, len(cur_stubs), created_tables=created_tables)
    return by_key, bound_keys


def new_dep_con(
    blobs_dir: Path,
    *,
    offline: bool = False,
    allowed_directories: Sequence[str | Path] = (),
) -> duckdb.DuckDBPyConnection:
    con = duck.connect(":memory:", threads=1, offline=offline)
    try:
        install_sql_helpers(con, blobs_dir=blobs_dir, offline=offline)
        con.execute("SET enable_view_dependencies=true")
        con.execute(f'CREATE TABLE main."citations" ({", ".join(f"{q(c)} {t}" for c, t in citations_sql.PUBLIC_CITATION_COLUMNS)})')
        if offline:
            duck.lock_external_access(con, allowed_directories=allowed_directories)
        return con
    except Exception:
        con.close()
        raise


def _probe_dep_pairs(con: duckdb.DuckDBPyConnection, active_aux: _DepAux | None) -> list[tuple[str, str]]:
    if active_aux is not None and active_aux.oid_map is not None:
        oid_map, base_refs = active_aux.oid_map, active_aux.base_refobjids
        if base_refs:
            return [
                pair for objid, refobjid in con.execute("SELECT objid, refobjid FROM duckdb_dependencies()").fetchall()
                if int(refobjid) not in base_refs and (pair := oid_map.get(int(objid))) is not None
            ]
        return [
            pair for (objid,) in con.execute("SELECT objid FROM duckdb_dependencies()").fetchall()
            if (pair := oid_map.get(int(objid))) is not None
        ]
    return [
        (str(sname).lower(), str(tname).lower())
        for sname, tname in con.execute(
            "SELECT t.schema_name, t.table_name FROM duckdb_dependencies() d "
            "JOIN duckdb_tables() t ON t.table_oid = d.objid JOIN duckdb_views() v ON v.view_oid = d.refobjid "
            "WHERE v.schema_name = '_laceleaf' AND v.view_name = '_dep_probe'"
        ).fetchall()
    ]


def probe_sql_dependencies(
    core: Core,
    con: duckdb.DuckDBPyConnection,
    rels: Mapping[str, RelationDescriptor],
    clean_sql: str,
    project: str | None,
    by_key: Mapping[tuple[str, str], str],
    bound_keys: Mapping[tuple[str, str], tuple[str, str]],
) -> tuple[tuple[str, str, tuple[str, ...], bool, tuple[tuple[str, str], ...], bool], bool, tuple[str, ...]]:
    reg_name = citations_sql.CITATION_REGISTRY_NAME
    aux = _DEP_AUX.get(core)
    active_aux = aux if (aux is not None and aux.con is con and aux.oid_map is not None) else None
    target_sp = ",".join(project_search_chain(project))
    if active_aux is None or active_aux.search_path != target_sp:
        con.execute(f"SET search_path = {lit(target_sp)}")
        if active_aux is not None:
            active_aux.search_path = target_sp
    try:
        try:
            con.execute(f"CREATE VIEW _laceleaf._dep_probe AS {clean_sql}")
        except duckdb.Error as exc:
            raise LaceleafError("invalid_sql", f"SQL failed to bind: {exc}") from None
        probe_schema = tuple((str(c), str(t)) for c, t, *_ in con.execute("DESCRIBE SELECT * FROM _laceleaf._dep_probe").fetchall())
        found: set[str] = set()
        uses_citations = False
        for sl, tl in _probe_dep_pairs(con, active_aux):
            if (sl, tl) == ("main", "citations"):
                uses_citations = True
                if reg_name in rels:
                    found.add(reg_name)
            elif (sl, tl) in by_key:
                found.add(by_key[(sl, tl)])
            elif (ev_owner := evidence_owner(tl)) is not None and (sl, ev_owner) in by_key:
                found.add(by_key[(sl, ev_owner)])
    finally:
        try:
            con.execute("DROP VIEW IF EXISTS _laceleaf._dep_probe")
        except duckdb.Error:
            if aux is not None and aux.con is con:
                aux.oid_map = None
    bound_sql, cacheable, unqualified, has_cte = _qualify_view_sql_ast(
        con, clean_sql, project=project, bound_keys=bound_keys
    )
    if aux is not None and aux.con is con:
        aux.last_probe_has_cte = has_cte
    return (clean_sql, bound_sql, tuple(sorted(found)), any(c.lower() == "unit_ref" for c, _ in probe_schema), probe_schema, uses_citations), cacheable, unqualified


def _dep_cache_put(
    core: Core, aux: _DepAux, key: tuple[str, str | None], entry: tuple[Any, ...],
) -> None:
    core._dep_cache[key] = entry
    core._dep_cache.move_to_end(key)
    aux.by_sql.setdefault(key[0], set()).add(key[1])
    while len(core._dep_cache) > _DEP_CACHE_MAX:
        evicted_key, _ = core._dep_cache.popitem(last=False)
        projs = aux.by_sql.get(evicted_key[0])
        if projs is not None:
            projs.discard(evicted_key[1])
            if not projs:
                del aux.by_sql[evicted_key[0]]


def _lookup_dep_cache(
    core: Core, aux: _DepAux, rels: Mapping[str, RelationDescriptor], sql: str, project: str | None, reg_name: str,
) -> tuple[str, str, tuple[str, ...], bool, tuple[tuple[str, str], ...], bool] | None:
    if not core._dep_cache and aux.by_sql:
        aux.by_sql.clear()
    cache_key = (sql, project)
    cached = core._dep_cache.get(cache_key)
    if cached is not None:
        if _dep_cache_valid(rels, cached, project, reg_name):
            core._dep_cache.move_to_end(cache_key)
            hit: tuple[str, str, tuple[str, ...], bool, tuple[tuple[str, str], ...], bool] = cached[0]
            return hit
        core._dep_cache.pop(cache_key, None)
        if (projs := aux.by_sql.get(sql)) is not None:
            projs.discard(project)
            if not projs:
                del aux.by_sql[sql]
    if (other_projs := aux.by_sql.get(sql)) is None:
        return None
    for other_proj in list(other_projs):
        if other_proj == project:
            continue
        other_entry = core._dep_cache.get((sql, other_proj))
        if other_entry is None:
            other_projs.discard(other_proj)
            continue
        new_shadow = _dep_cache_matches_project(rels, other_entry, project, reg_name)
        if new_shadow is not None:
            res: tuple[str, str, tuple[str, ...], bool, tuple[tuple[str, str], ...], bool] = other_entry[0]
            _dep_cache_put(core, aux, cache_key, (res, other_entry[1], new_shadow, other_entry[3], other_entry[4]))
            return res
    if not other_projs:
        aux.by_sql.pop(sql, None)
    return None


def _store_dep_cache(
    core: Core, aux: _DepAux, rels: Mapping[str, RelationDescriptor], sql: str, project: str | None,
    result: tuple[str, str, tuple[str, ...], bool, tuple[tuple[str, str], ...], bool],
    unqualified: tuple[str, ...], bound_keys: Mapping[tuple[str, str], tuple[str, str]],
) -> None:
    reg_name = citations_sql.CITATION_REGISTRY_NAME
    clean_sql, bound_sql = result[0], result[1]
    dep_sigs = tuple((d, _dep_stub_sig(d, rels[d])) for d in result[2] if d in rels)
    chain = project_search_chain(project)
    chain_proj = chain[:-1]
    shadow_keys = tuple(((s.lower(), u), bound_keys.get((s.lower(), u))) for u in unqualified for s in chain_proj)
    has_cite_reg = reg_name in rels
    allow_cross_project = not aux.last_probe_has_cte
    if allow_cross_project:
        unqual_resolved = tuple(
            (u, next((m for s in chain if (m := bound_keys.get((s.lower(), u))) is not None), None))
            for u in unqualified
        )
        entry: tuple[Any, ...] = (result, dep_sigs, shadow_keys, has_cite_reg, unqual_resolved)
    else:
        entry = (result, dep_sigs, shadow_keys, has_cite_reg)
    _dep_cache_put(core, aux, (sql, project), entry)
    if clean_sql != sql:
        _dep_cache_put(core, aux, (clean_sql, project), entry)
    if bound_sql not in {sql, clean_sql}:
        bound_result = (bound_sql, bound_sql, result[2], result[3], result[4], result[5])
        bound_entry: tuple[Any, ...] = (
            (bound_result, dep_sigs, (), has_cite_reg, ())
            if allow_cross_project
            else (bound_result, dep_sigs, (), has_cite_reg)
        )
        _dep_cache_put(core, aux, (bound_sql, project), bound_entry)


def _reset_dep_state(core: Core, aux: _DepAux, *, clear_cache: bool = False) -> None:
    """Close and reset the warm dependency connection (and optionally `_dep_cache`). Caller holds `_dep_lock`."""
    old_con, core._dep_box[0] = core._dep_box[0], None
    core._dep_stubs.clear()
    core._dep_schemas.clear()
    aux.reset_conn()
    if clear_cache:
        core._dep_cache.clear()
        aux.by_sql.clear()
    _close_quietly(old_con)


def _sync_dep_att_state(core: Core, aux: _DepAux, att_key: tuple[Any, ...]) -> bool:
    """Reconcile cached dep state with `att_key`; return True if `_dep_cache` may be checked."""
    if aux.dep_att_key is not None and aux.dep_att_key != att_key:
        if aux.dep_att_key:
            _reset_dep_state(core, aux, clear_cache=True)
        else:
            core._dep_cache.clear()
            aux.by_sql.clear()
        return False
    return aux.dep_att_key == att_key


def _extract_dep_warm(
    core: Core, snap: Revision, rels: Mapping[str, RelationDescriptor], sql: str, project: str | None, reg_name: str,
) -> tuple[str, str, tuple[str, ...], bool, tuple[tuple[str, str], ...], bool] | None:
    aux = _get_dep_aux(core)
    att_key = _read_att_key(core, rels)
    if att_key is None:
        if aux.dep_att_key or core._dep_cache:
            _reset_dep_state(core, aux, clear_cache=True)
        return None
    if _sync_dep_att_state(core, aux, att_key) and (
        cached := _lookup_dep_cache(core, aux, rels, sql, project, reg_name)
    ) is not None:
        return cached
    con = core._dependency_connection()
    clean_sql = _validate_single_select(con, sql)
    need_attach_bind = bool(att_key) and (aux.dep_att_key != att_key or aux.con is not con)
    try:
        by_key, bound_keys = sync_dep_stubs(core,
            con, rels, core._dep_stubs, core._dep_schemas, snap if need_attach_bind else None, sql=clean_sql
        )
    except Exception:
        _reset_dep_state(core, aux, clear_cache=need_attach_bind)
        raise
    if need_attach_bind and _has_attach_errors(core):
        core._dep_box[0] = None
        core._dep_stubs.clear()
        core._dep_schemas.clear()
        aux.reset_conn()
        core._dep_cache.clear()
        aux.by_sql.clear()
        try:
            return probe_sql_dependencies(core, con, rels, clean_sql, project, by_key, bound_keys)[0]
        finally:
            _close_quietly(con)
    aux.dep_att_key = att_key
    aux.last_probe_has_cte = True
    result, cacheable, unqualified = probe_sql_dependencies(core, con, rels, clean_sql, project, by_key, bound_keys)
    if cacheable:
        _store_dep_cache(core, aux, rels, sql, project, result, unqualified, bound_keys)
    return result


def extract_sql_dependencies(
    core: Core, rev: Revision, sql: str, *, project: str | None = None
) -> tuple[str, str, tuple[str, ...], bool, tuple[tuple[str, str], ...], bool]:
    reg_name = citations_sql.CITATION_REGISTRY_NAME
    snap = _snapshot_rev(rev)
    rels = snap.relations
    has_attachments = "_laceleaf_attachments" in rels or "_laceleaf_remote_meta" in rels

    with core._dep_lock:
        if not core._closed and (warm := _extract_dep_warm(core, snap, rels, sql, project, reg_name)) is not None:
            return warm

    eff_offline = core.offline or offline_mod.is_offline()
    con = new_dep_con(
        core.root / "blobs",
        offline=eff_offline,
        allowed_directories=core._offline_allowed_dirs() if eff_offline else (),
    )
    try:
        clean_sql = _validate_single_select(con, sql)
        by_key, bound_keys = sync_dep_stubs(core,
            con, rels, {}, {"main", "_laceleaf"}, snap if (has_attachments or _has_attach_errors(core)) else None
        )
        return probe_sql_dependencies(core, con, rels, clean_sql, project, by_key, bound_keys)[0]
    finally:
        con.close()
