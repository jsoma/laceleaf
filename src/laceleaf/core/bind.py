"""View binding, incremental connection sync, warm read cursors, and dependent view maintenance."""
from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from contextlib import AbstractContextManager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import duckdb

from .. import duck
from ..citations import sql as citations_sql
from ..errors import LaceleafError
from ..schema import lit, q
from ..storage import status_sql
from ..storage.catalog import JsonValue, RelationDescriptor, Revision, Transaction
from ..storage.graph import (
    PROJECTS_REGISTRY_NAME,
    _check_dependencies_and_acyclic,
    _source_allows_file_children,
    _validate_view_cite_columns,
    duckdb_evidence_ref,
    duckdb_ref,
    duckdb_schema,
    evidence_owner,
    parse_relation_name,
    project_search_chain,
    public_kind,
    refresh_order,
    relation_duckdb_parts,
    resync_view_schema,
    split_relation_name,
    stale_targets,
)
from ..storage.row_types import _carries_file_key, _is_meta_descriptor
from .dep_cache import extract_sql_dependencies
from .scan import _RevSnapshot, _snapshot_rev, install_sql_helpers, scan_sql

if TYPE_CHECKING:
    from .engine import Core


@dataclass(slots=True)
class _BoundState:
    rels: dict[str, RelationDescriptor] = field(default_factory=dict)
    bound_names: set[str] = field(default_factory=set)
    schemas: set[str] = field(default_factory=lambda: {"main", "_laceleaf"})
    citations_bound: bool = False
    view_sql: dict[str, str] = field(default_factory=dict)   # the SQL each bound view was created with
    unchecked: set[str] = field(default_factory=set)   # bound views kept through a revision change, not yet rechecked
    citations_sig: tuple[Any, ...] | None = None
    mat_names: set[str] = field(default_factory=set)   # catalog relations currently backed by `_laceleaf."<name>$mat"`


def _citation_views_sig(
    rev: Revision,
    deferred: AbstractSet[str],
    bound_names: AbstractSet[str],
) -> tuple[Any, ...]:
    """Signature of every input `citations_sql.bind_citation_views` depends on."""
    rels = rev.relations
    entries: list[tuple[Any, ...]] = []
    for n, d in sorted(rels.items()):
        if citations_sql.is_internal_name(n) or d.policy == "view" or n not in bound_names or n in deferred:
            continue
        cite_types = tuple((c, t.upper()) for c, t in d.schema if c in d.cite_columns) if d.cite_columns else ()
        file_info: Any = None
        if d.policy == "files":
            pub = d.meta.get("public_name")
            pub_ref = duckdb_ref(pub, rels[pub]) if isinstance(pub, str) and pub in bound_names and pub in rels else None
            src_name = str(pub) if isinstance(pub, str) and pub in rels else d.name
            src_desc = rels.get(src_name) or d
            has_pc = any(c == "page_count" for c, _ in src_desc.schema)
            probe_ref: str | None = None
            if not has_pc and d.name.startswith("_files__"):
                probe = f"_probe__{d.name[len('_files__'):]}"
                if probe in rels and any(c == "page_count" for c, _ in rels[probe].schema):
                    probe_ref = duckdb_ref(probe, rels[probe])
            file_info = (pub_ref, duckdb_ref(src_name, src_desc), has_pc, probe_ref)
        raw_acc = d.meta.get("accepted_sources")
        acc_sig: Any = None
        if isinstance(raw_acc, Mapping) and raw_acc:
            acc_sig = tuple(
                sorted(
                    (
                        str(k),
                        str(v.get("collection") or ""),
                        str(v.get("accepted_as") or ""),
                        v.get("page_count"),
                    )
                    for k, v in raw_acc.items()
                    if isinstance(v, Mapping)
                )
            )
        entries.append((n, duckdb_ref(n, d), d.policy, d.cite_columns, cite_types, file_info, acc_sig))
    return (citations_sql.CITATION_REGISTRY_NAME in rels, tuple(entries))


# Per-sync caches: stage fingerprints, relation columns, and the SQL each bound view was created with (kept on the
# connection's _BoundState, so a status view recomputed to the same SQL is not created again).
_BindCaches = tuple[dict[str, str | None], dict[str, dict[str, str] | None], dict[str, str]]


def _compute_deferred(rev: Revision) -> set[str]:
    cite_views = [n for n, d in rev.relations.items() if d.policy == "view" and d.meta.get("uses_citations")]
    deferred = set(cite_views) | (set(stale_targets(rev.relations, cite_views)) if cite_views else set())
    while deferred:
        extra = [
            n for n, d in rev.relations.items()
            if n not in deferred and d.policy == "view" and isinstance((sf := d.meta.get("status_for")), str)
            and sf in rev.relations and any(dep in deferred for dep in status_sql.status_extra_deps(rev, sf))
        ]
        if not extra:
            break
        deferred |= set(extra) | set(stale_targets(rev.relations, extra))
    return deferred


def _seed_closure_targets(
    rels: Mapping[str, RelationDescriptor], targets: Iterable[str], reg_name: str,
) -> tuple[deque[str], bool, bool]:
    queue: deque[str] = deque()
    need_citations = need_registry = False
    for raw in targets:
        if raw == "citations":
            need_citations = True
        elif raw == reg_name:
            need_registry = True
        elif raw in rels and not raw.startswith("_laceleaf"):
            queue.append(raw)
        elif (owner := evidence_owner(raw)) is not None and owner in rels and rels[owner].policy != "view" and rels[owner].cite_columns:
            queue.append(owner)
            need_registry = True
    return queue, need_citations, need_registry


def _relation_closure_deps(rev: Revision, desc: RelationDescriptor) -> tuple[list[object], bool]:
    raw_deps: list[object] = list(desc.dependencies)
    if desc.policy == "derived" and isinstance((srcs := desc.meta.get("sources")), list):
        raw_deps.extend(srcs)
        return raw_deps, False
    if desc.policy != "view":
        return raw_deps, False
    uses_citations = bool(desc.meta.get("uses_citations") or "cite_page" in str(desc.meta.get("sql") or "").lower())
    if isinstance((sf := desc.meta.get("status_for")), str) and sf in rev.relations:
        raw_deps.extend((sf, f"_status__{sf}", f"_scopes__{sf}", *status_sql.status_extra_deps(rev, sf)))
        if isinstance((sf_srcs := rev.relations[sf].meta.get("sources")), list):
            raw_deps.extend(sf_srcs)
    return raw_deps, uses_citations


def _drain_closure(rev: Revision, queue: deque[str], needed: set[str], reg_name: str) -> bool:
    rels = rev.relations
    need_citations = False
    while queue:
        n = queue.popleft()
        if n in needed or n not in rels:
            continue
        needed.add(n)
        raw_deps, uses_cites = _relation_closure_deps(rev, rels[n])
        if uses_cites:
            need_citations = True
        for dep in raw_deps:
            if isinstance(dep, str) and dep in rels and dep not in needed and (not dep.startswith("_laceleaf") or dep == reg_name):
                queue.append(dep)
    return need_citations


def _enqueue_citation_sources(
    rels: Mapping[str, RelationDescriptor], deferred: AbstractSet[str], queue: deque[str],
) -> None:
    for n, d in rels.items():
        if citations_sql.is_internal_name(n) or d.policy == "view" or n in deferred:
            continue
        queue.append(n)
        if d.policy != "files":
            continue
        if isinstance((pub := d.meta.get("public_name")), str) and pub in rels and pub not in deferred:
            queue.append(pub)
        if n.startswith("_files__") and (probe := f"_probe__{n[8:]}") in rels and probe not in deferred:
            queue.append(probe)


def _needs_citation_registry(rels: Mapping[str, RelationDescriptor], needed: AbstractSet[str]) -> bool:
    return any(
        n in rels and not citations_sql.is_internal_name(n) and rels[n].policy != "view" and rels[n].cite_columns
        for n in needed
    )


def _binding_closure(rev: Revision, targets: Iterable[str] | None) -> tuple[set[str], bool, set[str]]:
    """Return `(needed_relations, need_citations, deferred)` for `targets` (None = full catalog)."""
    rels, reg_name = rev.relations, citations_sql.CITATION_REGISTRY_NAME
    if targets is None:
        return {n for n in rels if not n.startswith("_laceleaf")} | {reg_name}, True, _compute_deferred(rev)

    queue, need_citations, need_registry = _seed_closure_targets(rels, targets, reg_name)
    needed: set[str] = set()
    if _drain_closure(rev, queue, needed, reg_name):
        need_citations = True
    deferred: set[str] = set()
    if need_citations:
        deferred = _compute_deferred(rev)
        _enqueue_citation_sources(rels, deferred, queue)
        _drain_closure(rev, queue, needed, reg_name)

    if need_registry or need_citations or _needs_citation_registry(rels, needed):
        needed.add(reg_name)
    return needed, need_citations, deferred


def _can_bind_extra_dep(
    node: str, name: str, bound_names: AbstractSet[str], deferred: AbstractSet[str], binding: AbstractSet[str],
) -> bool:
    return node not in bound_names and node not in binding and (name in deferred or node not in deferred)


def _bind_status_extra_deps(
    core: Core, con: duckdb.DuckDBPyConnection, rev: Revision, name: str, bound_names: set[str],
    deferred: AbstractSet[str], binding: set[str], caches: _BindCaches,
) -> None:
    sf = str(rev.relations[name].meta["status_for"])
    binding.add(name)
    try:
        for dep in status_sql.status_extra_deps(rev, sf):
            if not _can_bind_extra_dep(dep, name, bound_names, deferred, binding):
                continue
            for node in refresh_order(rev.relations, dep):
                if _can_bind_extra_dep(node, name, bound_names, deferred, binding) and _bind_relation_view(
                    core, con, rev, node, bound_names, deferred, binding, caches
                ):
                    bound_names.add(node)
    finally:
        binding.discard(name)


def _wrap_status_view_sql(
    core: Core, con: duckdb.DuckDBPyConnection, rev: Revision, desc: RelationDescriptor, sf: str,
    bound_names: AbstractSet[str], caches: _BindCaches,
) -> str:
    from ..sources import attach

    def _resolve_attached(ref_name: str) -> tuple[str | None, bool] | None:
        if attach.split(core, ref_name, rev) is None:
            return None
        ref_sql = attach.sql_name(core, ref_name, rev)
        if ref_sql is not None:
            return ref_sql, False
        alias = ref_name.partition(".")[0]
        return None, (alias in attach._state(core).errors)

    stale_cond = status_sql.status_stale_sql(
        rev,
        sf,
        con=con,
        resolve_attached=_resolve_attached,
        stage_fp_cache=caches[0],
        cols_cache=caches[1],
    )
    live_file_sql = status_sql.status_live_file_sources_sql(
        rev,
        sf,
        desc,
        bound_names=bound_names,
    )
    view_sql = str(desc.meta.get("bound_sql") or desc.meta["sql"])
    return status_sql.wrap_status_view_sql(
        view_sql,
        stale_cond=stale_cond,
        live_file_sql=live_file_sql,
    )


def _bind_relation_view(
    core: Core, con: duckdb.DuckDBPyConnection, rev: Revision, name: str, bound_names: set[str],
    deferred: AbstractSet[str], binding: set[str],
    caches: _BindCaches,
) -> bool:
    from ..sources import attach

    if name.startswith("_laceleaf") and name != citations_sql.CITATION_REGISTRY_NAME:
        return False
    d = rev.relations[name]
    ref = duckdb_ref(name, d)
    if d.policy != "view":
        con.execute(f"CREATE OR REPLACE VIEW {ref} AS SELECT * FROM {scan_sql(core.data_dir, d, rev.relations)}")
        citations_sql.bind_evidence_view(con, name, d, view_sql=caches[2])
        return True

    proj, _ = relation_duckdb_parts(name, d)
    raw_sf = d.meta.get("status_for")
    sf = raw_sf if isinstance(raw_sf, str) and raw_sf in rev.relations else None
    if sf is not None:
        _bind_status_extra_deps(core, con, rev, name, bound_names, deferred, binding, caches)
    if proj is not None:
        con.execute(f"SET search_path = {lit(','.join(project_search_chain(proj)))}")
    view_sql = (
        _wrap_status_view_sql(core, con, rev, d, sf, bound_names, caches)
        if sf is not None
        else str(d.meta.get("bound_sql") or d.meta["sql"])
    )
    try:
        if sf is not None and name in bound_names and caches[2].get(name) == view_sql:
            return True   # bound with exactly this SQL already: binding it again would only cost time
        con.execute(f"CREATE OR REPLACE VIEW {ref} AS {view_sql}")
        caches[2][name] = view_sql
        return True
    except duckdb.Error:
        if not attach.note_offline_view(core, name, view_sql):
            raise
        return False
    finally:
        if proj is not None:
            con.execute("SET search_path = 'main'")


def _is_status_view(desc: RelationDescriptor | None) -> bool:
    return desc is not None and desc.policy == "view" and isinstance(desc.meta.get("status_for"), str)


def _structural_sig(name: str, desc: RelationDescriptor | None) -> tuple[Any, ...] | None:
    """Properties that downstream views or derived `scan_sql` definitions depend on."""
    if desc is None:
        return None
    raw_srcs = desc.meta.get("sources")
    return (
        desc.policy,
        duckdb_ref(name, desc),
        desc.schema,
        desc.keys,
        desc.dependencies,
        desc.cite_columns,
        public_kind(desc),
        bool(desc.meta.get("has_unit_ref")),
        bool(desc.meta.get("uses_citations")),
        _carries_file_key(desc),
        _source_allows_file_children(desc),
        bool(desc.meta.get("source_discriminator")),
        bool(desc.meta.get("selection")),
        bool(desc.meta.get("group_by")),
        tuple(raw_srcs) if isinstance(raw_srcs, list) else None,
        desc.meta.get("status_for"),
        desc.meta.get("public_name"),
    )


def _classify_changed_relations(
    prev_rels: Mapping[str, RelationDescriptor],
    rels: Mapping[str, RelationDescriptor],
    changed: AbstractSet[str],
) -> tuple[set[str], set[str]]:
    structural_changed: set[str] = set()
    direct_rebind: set[str] = set()
    for n in changed:
        prev_d, new_d = prev_rels.get(n), rels.get(n)
        if _structural_sig(n, prev_d) != _structural_sig(n, new_d):
            structural_changed.add(n)
        elif prev_d is not None and new_d is not None:
            if new_d.policy == "view" and str(prev_d.meta.get("bound_sql") or prev_d.meta["sql"]) == str(
                new_d.meta.get("bound_sql") or new_d.meta["sql"]
            ):
                continue
            direct_rebind.add(n)
    return structural_changed, direct_rebind


def _transitive_dependents(rev_edges: Mapping[str, Sequence[str]], seeds: Iterable[str]) -> set[str]:
    q_dirty: deque[str] = deque(seeds)
    seen: set[str] = set(q_dirty)
    while q_dirty:
        for child in rev_edges.get(q_dirty.popleft(), ()):
            if child not in seen:
                seen.add(child)
                q_dirty.append(child)
    return seen


def _build_rev_edges(
    prev_rels: Mapping[str, RelationDescriptor], rels: Mapping[str, RelationDescriptor], reg_name: str,
) -> dict[str, list[str]]:
    rev_edges: dict[str, list[str]] = {}
    for n in prev_rels.keys() | rels.keys():
        if n == reg_name:
            continue
        prev_d, new_d = prev_rels.get(n), rels.get(n)
        for desc in (prev_d, new_d) if prev_d is not new_d else (prev_d,):
            if desc is None:
                continue
            srcs = desc.meta.get("sources") if desc.policy == "derived" else None
            for dep in (*desc.dependencies, *(srcs if isinstance(srcs, list) else ())):
                if isinstance(dep, str):
                    rev_edges.setdefault(dep, []).append(n)
    return rev_edges


def _drop_dirty_views(
    con: duckdb.DuckDBPyConnection, prev_rels: Mapping[str, RelationDescriptor],
    rels: Mapping[str, RelationDescriptor], bound_names: set[str],
    needed: AbstractSet[str] | None = None,
    mat_names: set[str] | None = None,
    view_sql: dict[str, str] | None = None,
) -> None:
    reg_name = citations_sql.CITATION_REGISTRY_NAME
    if mat_names is not None:
        for orphan in sorted(mat_names - prev_rels.keys()):
            con.execute(f"DROP TABLE IF EXISTS _laceleaf.{q(f'{orphan}$mat')}")
            mat_names.discard(orphan)
    tracked = bound_names | (mat_names if mat_names is not None else set())
    bound_rels = (tracked & prev_rels.keys()) - {reg_name}
    if not bound_rels:
        return
    changed = {n for n in (prev_rels.keys() | rels.keys()) if prev_rels.get(n) != rels.get(n)} - {reg_name}
    if not changed:
        return
    structural_changed, direct_rebind = _classify_changed_relations(prev_rels, rels, changed)
    rev_edges = _build_rev_edges(prev_rels, rels, reg_name)
    struct_dirty = _transitive_dependents(rev_edges, structural_changed)
    # Materialized `$mat` tables are frozen snapshots (CREATE TABLE AS SELECT), so any upstream
    # change (structural or data-only `parts` edit) invalidates downstream `$mat` relations and
    # requires dropping both `_laceleaf."<name>$mat"` and the view pinned to it.
    mat_dirty = (_transitive_dependents(rev_edges, changed) & mat_names) if mat_names else set()
    if needed is None:
        to_drop = (struct_dirty | _transitive_dependents(rev_edges, direct_rebind) | mat_dirty) & bound_rels
    else:
        # DuckDB views resolve underlying views dynamically at query time (`enable_view_dependencies=false`):
        # when an upstream changes only its data or same-schema SQL, downstream non-materialized views in
        # `needed` stay valid as long as every changed/dematerialized ancestor will be rebound in this sync.
        # Any view outside `needed`, any materialized `$mat` downstream of a change, or any view with an
        # unbound changed/dematerialized ancestor is dropped so no stale/dangling view remains.
        data_dirty = _transitive_dependents(rev_edges, direct_rebind)
        unbound_dirty = _transitive_dependents(rev_edges, (direct_rebind | mat_dirty) - needed)
        to_drop = (struct_dirty | direct_rebind | mat_dirty | unbound_dirty | (data_dirty - needed)) & bound_rels

    for n in sorted(to_drop):
        prev_d = prev_rels[n]
        if not citations_sql.is_internal_name(n) and prev_d.policy != "view" and prev_d.cite_columns:
            new_d = rels.get(n)
            keep_evidence = (
                new_d is not None
                and n in bound_names
                and (needed is None or n in needed)
                and (n in direct_rebind or n in mat_dirty)
                and n not in struct_dirty
                and new_d.policy != "view"
                and duckdb_evidence_ref(n, prev_d) == duckdb_evidence_ref(n, new_d)
                and prev_d.cite_columns == new_d.cite_columns
                and prev_d.schema == new_d.schema
            )
            if not keep_evidence:
                con.execute(f"DROP VIEW IF EXISTS {duckdb_evidence_ref(n, prev_d)}")
                if view_sql is not None:
                    view_sql.pop(citations_sql.evidence_view_key(n), None)
        con.execute(f"DROP VIEW IF EXISTS {duckdb_ref(n, prev_d)}")
        bound_names.discard(n)
        if mat_names is not None and n in mat_names:
            con.execute(f"DROP TABLE IF EXISTS _laceleaf.{q(f'{n}$mat')}")
            mat_names.discard(n)


def _required_schemas(
    core: Core, rev: Revision, needed: AbstractSet[str], project: str | None, include_all_projects: bool,
) -> set[str]:
    want: set[str] = {"main", "_laceleaf"} | (set(project_search_chain(project)) if project is not None else set())
    if include_all_projects:
        want.update(duckdb_schema(proj) for proj in core.registered_projects(rev))
    for n in needed:
        if n in rev.relations and n != citations_sql.CITATION_REGISTRY_NAME:
            want.update(project_search_chain(relation_duckdb_parts(n, rev.relations[n])[0]))
    return want


def _recheck_status_views(
    core: Core, con: duckdb.DuckDBPyConnection, rev: Revision, state: _BoundState, needed: AbstractSet[str],
    deferred: AbstractSet[str], binding: set[str], caches: _BindCaches,
) -> None:
    """Recompute each status view kept bound through a revision change, once this sync's closure covers it, and
    replace the ones whose SQL changed. One outside the closure stays unchecked until a sync that reads it.

    A status view's staleness reads relations its dependencies don't name (stage fingerprints, attached
    editions), so a sync can't tell from the changed set alone which status views went stale.
    """
    state.unchecked &= state.bound_names
    for name in sorted(state.unchecked & needed):
        if _is_status_view(rev.relations.get(name)):
            _bind_relation_view(core, con, rev, name, state.bound_names, deferred, binding, caches)
        state.unchecked.discard(name)
    ev_prefix = f"{citations_sql.EVIDENCE_VIEW_KEY}:"
    for name in [
        n for n in state.view_sql
        if n not in state.bound_names
        and not n.startswith(citations_sql.CITATION_VIEW_KEY)
        and not (n.startswith(ev_prefix) and n[len(ev_prefix):] in state.bound_names)
    ]:
        del state.view_sql[name]


def _evict_schema_evidence_views(view_sql: dict[str, str], schema: str) -> None:
    ev_prefix = f"{citations_sql.EVIDENCE_VIEW_KEY}:"
    schema_ddl_prefix = f"CREATE OR REPLACE VIEW {q(schema)}."
    for k in [
        k for k, v in view_sql.items()
        if k.startswith(ev_prefix) and v.startswith(schema_ddl_prefix)
    ]:
        del view_sql[k]


def _drop_stale_state(
    core: Core, con: duckdb.DuckDBPyConnection, rev: Revision, state: _BoundState,
    needed: AbstractSet[str], project: str | None,
) -> None:
    rels = rev.relations
    state.citations_bound = False
    _drop_dirty_views(con, state.rels, rels, state.bound_names, needed, state.mat_names, state.view_sql)
    state.unchecked |= state.bound_names   # kept through a revision change: rechecked before use
    live_schemas = _required_schemas(core, rev, rels.keys(), project, True)
    for s in sorted(state.schemas - live_schemas):
        con.execute(f"DROP SCHEMA IF EXISTS {q(s)} CASCADE")
        state.schemas.discard(s)
        _evict_schema_evidence_views(state.view_sql, s)
        state.citations_sig = None


def _sync_citation_registry(
    core: Core, con: duckdb.DuckDBPyConnection, rev: Revision, state: _BoundState, needed: AbstractSet[str],
) -> None:
    reg_name = citations_sql.CITATION_REGISTRY_NAME
    rels = rev.relations
    reg_changed = state.rels.get(reg_name) != rels.get(reg_name)
    rebind_reg = (reg_name in needed and reg_name not in state.bound_names) or (
        reg_changed and (reg_name in needed or reg_name in state.bound_names)
    )
    if rebind_reg:
        citations_sql.bind_citation_registry(con, rev, scan_sql=lambda desc: scan_sql(core.data_dir, desc, rels))
        state.bound_names.add(reg_name)
    if (reg_changed or rebind_reg) and reg_name in state.mat_names:
        con.execute(f"DROP TABLE IF EXISTS _laceleaf.{q(f'{reg_name}$mat')}")
        state.mat_names.discard(reg_name)


def _bind_view_batch(
    core: Core, con: duckdb.DuckDBPyConnection, rev: Revision, state: _BoundState,
    names: Iterable[str], deferred: AbstractSet[str], caches: _BindCaches, *, skip_deferred: bool,
) -> None:
    rels = rev.relations
    skip_set = {citations_sql.CITATION_REGISTRY_NAME, PROJECTS_REGISTRY_NAME}
    binding: set[str] = set()
    for name in sorted(names):
        if name in state.bound_names or name in skip_set:
            continue
        for node in refresh_order(rels, name):
            if (
                node not in state.bound_names and node not in skip_set
                and (not skip_deferred or node not in deferred)
                and _bind_relation_view(core, con, rev, node, state.bound_names, deferred, binding, caches)
            ):
                state.bound_names.add(node)


def sync_connection(
    core: Core, con: duckdb.DuckDBPyConnection, rev: Revision, state: _BoundState, *,
    project: str | None = None, targets: Iterable[str] | None = None, closure: tuple[set[str], bool, set[str]] | None = None,
) -> _BoundState:
    """Incrementally sync `con` to `rev` for `targets`, dropping stale views and binding missing ones."""
    rels = rev.relations
    needed, need_citations, deferred = closure if closure is not None else _binding_closure(rev, targets)
    for s in sorted(_required_schemas(core, rev, needed, project, targets is None) - state.schemas):
        con.execute(f"CREATE SCHEMA IF NOT EXISTS {q(s)}")
        state.schemas.add(s)

    if state.rels != rels:
        _drop_stale_state(core, con, rev, state, needed, project)

    _sync_citation_registry(core, con, rev, state, needed)
    caches: _BindCaches = ({}, {}, state.view_sql)

    _bind_view_batch(core, con, rev, state, (n for n in needed if n not in deferred), deferred, caches, skip_deferred=True)
    if need_citations and not state.citations_bound:
        cite_sig = _citation_views_sig(rev, deferred, state.bound_names)
        if state.citations_sig != cite_sig:
            citations_sql.bind_citation_views(
                con, rev, deferred, state.bound_names, state.view_sql, data_dir=core.data_dir,
            )
            state.citations_sig = cite_sig
        state.citations_bound = True
    _bind_view_batch(core, con, rev, state, (n for n in needed if n in deferred), deferred, caches, skip_deferred=False)
    _recheck_status_views(core, con, rev, state, needed, deferred, set(), caches)

    con.execute("SET search_path = 'main'")
    state.rels = dict(rels)
    return state


def bind_connection(
    core: Core, rev: Revision, *, project: str | None = None,
    targets: Iterable[str] | None = None, closure: tuple[set[str], bool, set[str]] | None = None,
    view_sql: dict[str, str] | None = None,
    extra_allowed_dirs: Sequence[str | Path] = (),
) -> duckdb.DuckDBPyConnection:
    """Bind relations (all or scoped to `targets`), schemas, views, `_laceleaf_citations`, `main.citations`, and helpers."""
    from .. import offline as offline_mod
    from ..sources import attach

    rev = _snapshot_rev(rev)
    eff_offline = bool(getattr(core, "offline", False)) or offline_mod.is_offline()

    con = duck.connect(":memory:", offline=eff_offline)
    try:
        if (scratch_dir := getattr(core, "scratch_dir", None)) is not None:
            tmp_dir = scratch_dir / "tmp"
            tmp_dir.mkdir(parents=True, exist_ok=True)
            con.execute(f"SET temp_directory = {lit(str(tmp_dir))}")
        if eff_offline:
            duck.lock_external_access(con, allowed_directories=(*core._offline_allowed_dirs(), *extra_allowed_dirs))
        install_sql_helpers(con, blobs_dir=core.root / "blobs", offline=eff_offline)
        with offline_mod.offline_scope(eff_offline):
            attach.bind_attached(core, con, rev)
            state = _BoundState(view_sql=view_sql if view_sql is not None else {})   # the caller keeps view_sql for later syncs
            sync_connection(core, con, rev, state, project=project, targets=targets, closure=closure)
        if project is not None:
            con.execute(f"SET search_path = {lit(','.join(project_search_chain(project)))}")
        return con
    except Exception:
        con.close()
        raise


def read_cursor(
    core: Core, rev: Revision, *, project: str | None = None, targets: Iterable[str] | None = None
) -> AbstractContextManager[duckdb.DuckDBPyConnection]:
    from .pool import checkout_read_cursor

    return checkout_read_cursor(core, rev, project=project, targets=targets)


def _shadowed_view_candidates(
    relations: Mapping[str, RelationDescriptor], changed_name: str, changed_proj: str,
) -> list[tuple[int, str, str]]:
    candidates: list[tuple[int, str, str]] = []
    for vname, desc in relations.items():
        if desc.policy != "view" or vname == changed_name or _is_meta_descriptor(vname):
            continue
        vp, _ = split_relation_name(vname)
        if vp is not None and (vp == changed_proj or vp.startswith(f"{changed_proj}.")):
            candidates.append((vp.count("."), vname, vp))
    candidates.sort()
    return candidates


def _rebind_one_view(core: Core, tx: Transaction, vname: str, vp: str) -> bool:
    desc = tx.relations[vname]
    clean_sql, bound_sql, extracted_deps, has_unit_ref, view_schema, uses_citations = (
        extract_sql_dependencies(core, tx, str(desc.meta["sql"]), project=vp)
    )
    deps = _check_dependencies_and_acyclic(tx.relations, vname, extracted_deps)
    if desc.cite_columns:
        _validate_view_cite_columns(vname, desc.cite_columns, view_schema)
    new_meta: dict[str, JsonValue] = {
        **desc.meta,
        "sql": clean_sql,
        "bound_sql": bound_sql,
        "has_unit_ref": has_unit_ref,
    }
    if uses_citations:
        new_meta["uses_citations"] = True
    else:
        new_meta.pop("uses_citations", None)
    if deps == desc.dependencies and view_schema == desc.schema and new_meta == desc.meta:
        return False
    tx.set_relation(replace(desc, dependencies=deps, schema=view_schema, meta=new_meta))
    return True


def rebind_shadowed_views(core: Core, tx: Transaction, changed_name: str) -> None:
    """Atomically re-extract dependencies for views in `changed_name`'s project or descendants."""
    changed_proj, _ = split_relation_name(changed_name)
    if changed_proj is None:
        return
    candidates = _shadowed_view_candidates(tx.relations, changed_name, changed_proj)
    if not candidates:
        return
    rebound = [vname for _, vname, vp in candidates if _rebind_one_view(core, tx, vname, vp)]
    if not rebound:
        return
    relations = tx.relations
    dep_views = [dep for dep in stale_targets(relations, rebound) if relations[dep].policy == "view"]
    try:
        with core._read_cursor(_RevSnapshot(tx.revision, relations, uncommitted=True), targets=[*rebound, *dep_views]) as con:
            for dep in dep_views:
                resync_view_schema(con, tx, dep, relations[dep])
    except duckdb.Error as exc:
        raise LaceleafError("invalid_sql", f"shadowing {changed_name!r} breaks a dependent view: {exc}") from None


def refresh_dependent_view_schemas(core: Core, tx: Transaction, changed_name: str) -> None:
    """Keep recorded output schemas of dependent views in step after a relation's schema evolves."""
    from ..sources import attach

    relations = tx.relations
    dep_views = [
        dep
        for dep in stale_targets(relations, [changed_name])
        if dep in relations and relations[dep].policy == "view"
    ]
    if not dep_views:
        return
    try:
        with core._read_cursor(_RevSnapshot(tx.revision, relations, uncommitted=True), targets=[changed_name, *dep_views]) as con:
            offline_views = attach._state(core).offline_views
            for dep in dep_views:
                if dep in offline_views:
                    continue
                resync_view_schema(con, tx, dep, relations[dep])
    except duckdb.Error as exc:
        raise LaceleafError("invalid_sql", f"schema update on {changed_name!r} breaks a dependent view: {exc}") from None


def sync_stage_status_fallbacks(core: Core, tx: Transaction, changed: str) -> None:
    """Fall back internal recipe status views whose live selection broke on view edit, and restore healed ones."""
    for dep in stale_targets(tx.relations, [changed]):
        desc = tx.relations.get(dep)
        if desc is None or desc.policy != "view":
            continue
        fb_sql = desc.meta.get("stage_fallback_sql")
        if not isinstance(fb_sql, str) or desc.meta.get("stage_fallback_active"):
            continue
        dep_proj, _ = parse_relation_name(dep)
        try:
            extract_sql_dependencies(core,
                tx, str(desc.meta.get("stage_live_sql") or desc.meta["sql"]), project=dep_proj
            )
        except LaceleafError:
            clean_sql, bound_sql, ext_deps, has_uref, dep_schema, uses_cites = extract_sql_dependencies(core,
                tx, fb_sql, project=dep_proj
            )
            dep_deps = _check_dependencies_and_acyclic(tx.relations, dep, ext_deps)
            dep_meta = {
                **desc.meta,
                "sql": clean_sql,
                "bound_sql": bound_sql,
                "has_unit_ref": has_uref,
                "stage_fallback_active": True,
            }
            if uses_cites:
                dep_meta["uses_citations"] = True
            else:
                dep_meta.pop("uses_citations", None)
            tx.set_relation(replace(desc, schema=dep_schema, dependencies=dep_deps, meta=dep_meta))

    for rel_name, desc in list(tx.relations.items()):
        if desc.policy != "view" or not desc.meta.get("stage_fallback_active"):
            continue
        live_sql = desc.meta.get("stage_live_sql")
        if not isinstance(live_sql, str):
            continue
        dep_proj, _ = parse_relation_name(rel_name)
        try:
            clean_sql, bound_sql, ext_deps, has_uref, dep_schema, uses_cites = extract_sql_dependencies(core,
                tx, live_sql, project=dep_proj
            )
        except LaceleafError:
            continue
        dep_deps = _check_dependencies_and_acyclic(tx.relations, rel_name, ext_deps)
        dep_meta = {
            **desc.meta,
            "sql": clean_sql,
            "bound_sql": bound_sql,
            "has_unit_ref": has_uref,
            "stage_fallback_active": False,
        }
        if uses_cites:
            dep_meta["uses_citations"] = True
        else:
            dep_meta.pop("uses_citations", None)
        tx.set_relation(replace(desc, schema=dep_schema, dependencies=dep_deps, meta=dep_meta))
