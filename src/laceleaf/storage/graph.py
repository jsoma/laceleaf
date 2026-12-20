"""Core naming, project/schema mapping, dependency graph, input pinning, and manifest export."""
from __future__ import annotations

import hashlib
import json
import re
from collections import deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal, cast

from ..errors import LaceleafError
from ..schema import check_name, lit, prune_bindings, q
from .catalog import JsonValue, RelationDescriptor, Revision, Transaction
from .refs import CHUNK_UNIT, COLLECTION_NAME_RE, ENTITY_RE, PLUGIN_UNIT, REGION_UNIT

if TYPE_CHECKING:
    import duckdb

    from ..core.engine import Core

PROJECTS_REGISTRY_NAME: str = "_laceleaf_projects"
_RESERVED_SCHEMAS: frozenset[str] = frozenset(
    {"main", "_laceleaf", "temp", "system", "pg_catalog", "information_schema", "memory"}
)
_PUBLIC_KINDS: frozenset[str] = frozenset({"table", "collection", "layer", "view"})
_FILE_CHILD_PAT: str = (
    r"^(" + COLLECTION_NAME_RE + r":" + ENTITY_RE + r")(?:p([1-9][0-9]*)|c(0|[1-9][0-9]*)u([1-9][0-9]*))[.]([0-9a-f]+)$"
)
_CHUNK_UNIT_PAT: str = CHUNK_UNIT.format(COLLECTION_NAME_RE)
_PLUGIN_UNIT_PAT: str = PLUGIN_UNIT.format(COLLECTION_NAME_RE)
_REGION_UNIT_PAT: str = REGION_UNIT.format(COLLECTION_NAME_RE)
_FILE_CHILD_RE: re.Pattern[str] = re.compile(_FILE_CHILD_PAT)
_CHUNK_UNIT_RE: re.Pattern[str] = re.compile(_CHUNK_UNIT_PAT)
_PLUGIN_UNIT_RE: re.Pattern[str] = re.compile(_PLUGIN_UNIT_PAT)
_REGION_UNIT_RE: re.Pattern[str] = re.compile(_REGION_UNIT_PAT)


def _splitter_parent_ref(unit_ref: str, *, allow_file_children: bool) -> str | None:
    """Return the parent unit_ref for a recognized splitter child ref, or None."""
    m = _CHUNK_UNIT_RE.match(unit_ref)
    if m is not None:
        return f"{m[1]}.{m[5]}"
    m = _REGION_UNIT_RE.match(unit_ref)
    if m is not None:
        return f"{m[1]}.{m[5]}"
    if allow_file_children:
        m = _FILE_CHILD_RE.match(unit_ref)
        if m is not None:
            return f"{m[1]}.{m[5]}"
        m = _PLUGIN_UNIT_RE.match(unit_ref)
        if m is not None:
            return f"{m[1]}.{m[4]}"
    return None


def _source_allows_file_children(desc: RelationDescriptor) -> bool:
    return desc.policy in ("files", "view") or public_kind(desc) == "collection"


def _splitter_parent_sql(*, allow_file_children: bool, col: str = "input_unit_ref") -> str:
    chunk_case = (
        f"WHEN regexp_matches({col}, {lit(_CHUNK_UNIT_PAT)}) "
        f"THEN regexp_extract({col}, {lit(_CHUNK_UNIT_PAT)}, 1) || '.' || regexp_extract({col}, {lit(_CHUNK_UNIT_PAT)}, 5)"
    )
    region_case = (
        f"WHEN regexp_matches({col}, {lit(_REGION_UNIT_PAT)}) "
        f"THEN regexp_extract({col}, {lit(_REGION_UNIT_PAT)}, 1) || '.' || regexp_extract({col}, {lit(_REGION_UNIT_PAT)}, 5)"
    )
    if not allow_file_children:
        return f"CASE {chunk_case} {region_case} END"
    file_case = (
        f"WHEN regexp_matches({col}, {lit(_FILE_CHILD_PAT)}) "
        f"THEN regexp_extract({col}, {lit(_FILE_CHILD_PAT)}, 1) || '.' || regexp_extract({col}, {lit(_FILE_CHILD_PAT)}, 5)"
    )
    plugin_case = (
        f"WHEN regexp_matches({col}, {lit(_PLUGIN_UNIT_PAT)}) "
        f"THEN regexp_extract({col}, {lit(_PLUGIN_UNIT_PAT)}, 1) || '.' || regexp_extract({col}, {lit(_PLUGIN_UNIT_PAT)}, 4)"
    )
    return f"CASE {chunk_case} {region_case} {file_case} {plugin_case} END"


@dataclass(frozen=True)
class WriteSummary:
    added: int = 0
    changed: int = 0
    unchanged: int = 0
    removed: int = 0
    assigned_ids: range | None = None
    notices: list[str] = field(default_factory=list)
    conflicts: tuple[Any, ...] = ()

    def __str__(self) -> str:
        return f"{self.added} added, {self.changed} changed, {self.unchanged} unchanged, {self.removed} removed"


@dataclass(frozen=True)
class ReclaimSummary:
    parts: int = 0
    blobs: int = 0
    pages: int = 0


# ---------------------------------------------------------------------------
# Project-qualified naming, DuckDB schema mapping, and public kind helpers
# ---------------------------------------------------------------------------

def validate_project_name(project: str) -> str:
    """Validate a dot-qualified project path (e.g. `alice` or `alice.housing`)."""
    if not isinstance(project, str) or not project:
        raise LaceleafError("invalid_argument", f"invalid project name {project!r}")
    segs = project.split(".")
    for seg in segs:
        check_name(seg, "project name")
        if "__" in seg:
            raise LaceleafError("invalid_argument", f"project name {project!r} cannot contain '__'")
    schema = "__".join(segs)
    if schema.lower() in _RESERVED_SCHEMAS:
        raise LaceleafError("invalid_argument", f"project name {project!r} uses reserved schema {schema!r}")
    return project


def split_relation_name(name: str) -> tuple[str | None, str]:
    """Split an already-validated or internal catalog descriptor name into `(project_or_None, local_name)`."""
    if "." not in name:
        return None, name
    proj, _, local = name.rpartition(".")
    return proj, local


def relation_duckdb_parts(name: str, desc: RelationDescriptor | None = None) -> tuple[str | None, str]:
    """Return `(project_or_None, local_sql_name)`, keeping made document collections in their owner's schema."""
    if desc is not None and isinstance(desc.meta.get("made_for"), str):
        owner_proj, owner_local = split_relation_name(str(desc.meta["made_for"]))
        col = str(desc.meta.get("made_col") or name.rpartition(".")[2])
        prefix = "_files__" if desc.policy == "files" else ""
        return owner_proj, f"{prefix}{owner_local}.{col}"
    return split_relation_name(name)


def parse_relation_name(name: str) -> tuple[str | None, str]:
    """Split a canonical relation name into `(project_or_None, local_name)` and validate every segment."""
    if not isinstance(name, str) or not name:
        raise LaceleafError("invalid_argument", f"invalid relation name {name!r}")
    if "." not in name:
        check_name(name, "relation name")
        return None, name
    proj, _, local = name.rpartition(".")
    validate_project_name(proj)
    check_name(local, "relation name")
    if "__" in local:
        raise LaceleafError("invalid_argument", f"relation name {name!r} cannot contain '__'")
    return proj, local


def duckdb_schema(project: str | None) -> str:
    return "main" if project is None else project.replace(".", "__")


def project_from_schema(schema: str) -> str | None:
    return None if schema == "main" else schema.replace("__", ".")


def duckdb_ref(name: str, desc: RelationDescriptor | None = None) -> str:
    proj, local = relation_duckdb_parts(name, desc)
    return f"{q(duckdb_schema(proj))}.{q(local)}"


EVIDENCE_SUFFIX: str = "_evidence"


def evidence_name(name: str) -> str:
    """Return the companion evidence view name `<name>_evidence`."""
    return f"{name}{EVIDENCE_SUFFIX}"


def evidence_owner(name: str, *, case_insensitive: bool = False) -> str | None:
    """Return the owner relation name if `name` ends with `_evidence`, else None."""
    matched = name.lower().endswith(EVIDENCE_SUFFIX) if case_insensitive else name.endswith(EVIDENCE_SUFFIX)
    return name[: -len(EVIDENCE_SUFFIX)] if matched and len(name) > len(EVIDENCE_SUFFIX) else None


def duckdb_evidence_ref(name: str, desc: RelationDescriptor | None = None) -> str:
    proj, local = relation_duckdb_parts(name, desc)
    return f"{q(duckdb_schema(proj))}.{q(evidence_name(local))}"


def project_search_chain(project: str | None) -> tuple[str, ...]:
    if project is None:
        return ("main",)
    segs = project.split(".")
    return tuple("__".join(segs[:i]) for i in range(len(segs), 0, -1)) + ("main",)


def resolve_name(rev: Revision, name: str, *, project: str | None = None) -> str | None:
    """Resolve `name` within `project` (child -> ancestors -> root) or directly if dot-qualified."""
    if "." in name:
        return name if name in rev.relations else None
    if project is not None:
        segs = project.split(".")
        for i in range(len(segs), 0, -1):
            candidate = f"{'.'.join(segs[:i])}.{name}"
            if candidate in rev.relations:
                return candidate
    return name if name in rev.relations else None


def is_internal_descriptor(desc: RelationDescriptor) -> bool:
    return bool(desc.meta.get("internal")) or desc.name.startswith(
        ("_laceleaf", "_files__", "_file_meta__", "_probe__", "_probe_in__", "_scopes__")
    )


def public_kind(desc: RelationDescriptor) -> Literal["table", "collection", "layer", "view"] | None:
    """Return the public kind (`table`, `collection`, `layer`, `view`) or `None` for internal descriptors."""
    if is_internal_descriptor(desc):
        return None
    override = desc.meta.get("public_kind")
    if isinstance(override, str) and override in _PUBLIC_KINDS:
        return cast(Literal["table", "collection", "layer", "view"], override)
    if desc.policy == "keyed":
        return "table"
    if desc.policy == "files":
        return "collection"
    if desc.policy == "derived":
        return "layer"
    return "view"


def _check_case_collision(relations: Mapping[str, RelationDescriptor], name: str) -> None:
    if name in relations:
        return
    proj, local = split_relation_name(name)
    key = (duckdb_schema(proj).lower(), local.lower())
    for existing in relations:
        if existing.startswith("_laceleaf"):
            continue
        ep, el = split_relation_name(existing)
        if (duckdb_schema(ep).lower(), el.lower()) == key:
            raise LaceleafError("name_collision", f"relation {name!r} collides case-insensitively with {existing!r}")
    att_desc = relations.get("_laceleaf_attachments")
    if att_desc is not None and isinstance(att_desc.meta.get("attachments"), dict):
        top = (proj.split(".", 1)[0] if proj is not None else local).lower()
        for alias in att_desc.meta["attachments"]:
            if str(alias).lower() == top:
                raise LaceleafError("name_collision", f"relation {name!r} collides with attached alias {alias!r}")


@dataclass(frozen=True)
class DerivedSummary:
    published: int = 0
    stale: int = 0


@dataclass(frozen=True)
class InputPin:
    """Immutable snapshot of input identities captured before lock-free derived compute."""

    revision: int
    sources: tuple[str, ...]
    references: tuple[str, ...]
    pinned_identities: Mapping[str, str]
    source_identities: Mapping[str, str]


# ---------------------------------------------------------------------------
# Unified dependency graph (iterative; zero recursion-depth limit)
# ---------------------------------------------------------------------------

def _reverse_edges(relations: Mapping[str, RelationDescriptor]) -> dict[str, list[str]]:
    rev: dict[str, list[str]] = {name: [] for name in relations}
    for name, desc in relations.items():
        for dep in desc.dependencies:
            if dep in rev:
                rev[dep].append(name)
    for children in rev.values():
        children.sort()
    return rev


def dependents(relations: Mapping[str, RelationDescriptor], target: str) -> list[str]:
    """Transitive dependents of `target` in exact drop order (leaves first, excluding `target`)."""
    if target not in relations:
        return []
    rev = _reverse_edges(relations)
    visited: set[str] = {target}
    order: list[str] = []
    stack: list[tuple[str, bool]] = [(child, False) for child in reversed(rev[target])]
    while stack:
        node, expanded = stack.pop()
        if expanded:
            order.append(node)
            continue
        if node in visited:
            continue
        visited.add(node)
        stack.append((node, True))
        for child in reversed(rev[node]):
            if child not in visited:
                stack.append((child, False))
    return order


def check_drop(relations: Mapping[str, RelationDescriptor], name: str) -> None:
    """Refuse dropping `name` if any relation or view depends on it, naming dependents in drop order."""
    if name not in relations:
        raise LaceleafError("unknown_name", f"relation {name!r} does not exist")
    deps = dependents(relations, name)
    if deps:
        raise LaceleafError(
            "has_dependents",
            f"cannot drop {name!r} because other relations depend on it; drop in order: {', '.join(deps)}",
        )


def refresh_order(relations: Mapping[str, RelationDescriptor], target: str) -> list[str]:
    """Ancestors of `target` plus `target` in topological order (sources before dependents)."""
    if target not in relations:
        raise LaceleafError("unknown_name", f"relation {target!r} does not exist")
    visited: set[str] = set()
    order: list[str] = []
    stack: list[tuple[str, bool]] = [(target, False)]
    while stack:
        node, expanded = stack.pop()
        if expanded:
            order.append(node)
            continue
        if node in visited:
            continue
        visited.add(node)
        stack.append((node, True))
        for dep in reversed(relations[node].dependencies):
            if dep in relations and dep not in visited:
                stack.append((dep, False))
    return order


def stale_targets(relations: Mapping[str, RelationDescriptor], changed: Sequence[str]) -> list[str]:
    """Transitive dependents of `changed` in refresh order (parents before children)."""
    rev = _reverse_edges(relations)
    seen: set[str] = set()
    q_nodes: deque[str] = deque()
    for src in changed:
        for child in rev.get(src, ()):
            if child not in seen:
                seen.add(child)
                q_nodes.append(child)
    while q_nodes:
        cur = q_nodes.popleft()
        for child in rev.get(cur, ()):
            if child not in seen:
                seen.add(child)
                q_nodes.append(child)
    if not seen:
        return []
    indeg: dict[str, int] = {n: sum(1 for d in relations[n].dependencies if d in seen) for n in seen}
    ready = deque(sorted(n for n, deg in indeg.items() if deg == 0))
    out: list[str] = []
    while ready:
        n = ready.popleft()
        out.append(n)
        for child in rev.get(n, ()):
            if child in indeg:
                indeg[child] -= 1
                if indeg[child] == 0:
                    ready.append(child)
    return out


def _validate_view_cite_columns(
    view_name: str,
    cite_columns: Sequence[str],
    schema: tuple[tuple[str, str], ...],
) -> None:
    if not cite_columns:
        return
    tmap = {c: t.upper() for c, t in schema}
    for col in cite_columns:
        if col not in tmap:
            raise LaceleafError("invalid_argument", f"view {view_name!r} cite_columns names unknown column {col!r}")
        if tmap[col] not in ("VARCHAR", "VARCHAR[]"):
            raise LaceleafError(
                "invalid_argument",
                f"view {view_name!r} cite_columns column {col!r} has type {tmap[col]!r}, expected VARCHAR or VARCHAR[]",
            )


def resync_view_schema(con: duckdb.DuckDBPyConnection, tx: Transaction, name: str, desc: RelationDescriptor) -> None:
    """Re-describe view `name` on `con` and record its output schema and `has_unit_ref` in `tx` when they changed."""
    cols = con.execute(f"DESCRIBE SELECT * FROM {duckdb_ref(name, desc)}").fetchall()
    schema = tuple((str(c), str(t)) for c, t, *_ in cols)
    if desc.cite_columns:
        _validate_view_cite_columns(name, desc.cite_columns, schema)
    meta = {**desc.meta, "has_unit_ref": any(c.lower() == "unit_ref" for c, _ in schema)}
    if isinstance(meta.get("bindings"), dict):
        pruned = prune_bindings(meta["bindings"], [c for c, _ in schema])
        if pruned:
            meta["bindings"] = pruned
        else:
            meta.pop("bindings", None)
    if schema != desc.schema or meta != desc.meta:
        tx.set_relation(replace(desc, schema=schema, meta=meta))


def _check_dependencies_and_acyclic(
    relations: Mapping[str, RelationDescriptor],
    name: str,
    dependencies: Sequence[str],
) -> tuple[str, ...]:
    deps = tuple(dict.fromkeys(dependencies))
    for dep in deps:
        if dep == name:
            raise LaceleafError("cycle", f"relation {name!r} cannot depend on itself")
        if dep not in relations:
            raise LaceleafError("unknown_name", f"dependency {dep!r} of {name!r} does not exist")
    seen: set[str] = set()
    stack = list(deps)
    while stack:
        cur = stack.pop()
        if cur == name:
            raise LaceleafError("cycle", f"adding dependencies {list(deps)} to {name!r} would create a cycle")
        if cur in seen:
            continue
        seen.add(cur)
        if cur in relations:
            stack.extend(relations[cur].dependencies)
    return deps


# ---------------------------------------------------------------------------
# Input pinning & static manifest export (shared across all catalog backends)
# ---------------------------------------------------------------------------

def _descriptor_identity(desc: RelationDescriptor) -> str:
    payload: dict[str, Any] = {
        "name": desc.name,
        "policy": desc.policy,
        "schema": [[c, t] for c, t in desc.schema],
        "keys": list(desc.keys),
        "cite_columns": list(desc.cite_columns),
        "parts": list(desc.parts),
        "dependencies": list(desc.dependencies),
        "sql": desc.meta.get("sql"),
    }
    if "attachments" in desc.meta:
        payload["attachments"] = desc.meta["attachments"]
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _cited_relation_names(refs: Iterable[str]) -> list[str]:
    targets: set[str] = set()
    for ref in refs:
        if not isinstance(ref, str) or ref.startswith("edition/"):
            continue
        unit_part = ref[5:] if ref.startswith("unit:") and "#" not in ref else ref.partition("#")[0]
        rel, sep, _ = unit_part.partition(":")
        if sep and rel and not rel.startswith("_laceleaf"):
            targets.add(rel)
    return sorted(targets)


def _merge_cited_relations(
    existing_meta: Mapping[str, JsonValue] | None,
    saved_refs: Iterable[str],
    *,
    replace_existing: bool = False,
) -> list[str]:
    batch = set(_cited_relation_names(saved_refs))
    if not replace_existing and existing_meta is not None:
        prev = existing_meta.get("cited_relations")
        if isinstance(prev, list):
            batch.update(x for x in prev if isinstance(x, str))
    return sorted(batch)


def _is_direct_citation_feeder(rel_name: str, desc: RelationDescriptor, deferred: set[str]) -> bool:
    made_for = desc.meta.get("made_for")
    return (
        not rel_name.startswith("_laceleaf")
        and desc.policy != "view"
        and bool(desc.cite_columns)
        and rel_name not in deferred
        and not (isinstance(made_for, str) and made_for in deferred)
    )


def _citation_feeder_neighbors(rel_name: str, desc: RelationDescriptor) -> list[str]:
    neighbors: list[str] = list(desc.dependencies)
    if desc.policy == "files":
        for key in ("made_for", "public_name"):
            val = desc.meta.get(key)
            if isinstance(val, str):
                neighbors.append(val)
        if rel_name.startswith("_files__"):
            neighbors.append(f"_probe__{rel_name[len('_files__'):]}")
    cited_rels = desc.meta.get("cited_relations")
    if isinstance(cited_rels, list):
        neighbors.extend(t for t in cited_rels if isinstance(t, str))
    return neighbors


def _citation_feeder_names(relations: Mapping[str, RelationDescriptor]) -> list[str]:
    """Deterministic sorted names of relations whose changes can affect `main.citations`."""
    cite_views = [n for n, d in relations.items() if d.policy == "view" and d.meta.get("uses_citations")]
    deferred = set(cite_views) | (set(stale_targets(relations, cite_views)) if cite_views else set())

    feeders: set[str] = set()
    queue: deque[str] = deque()

    def _enqueue(rel_name: str) -> None:
        if rel_name in relations and rel_name not in deferred and rel_name not in feeders:
            feeders.add(rel_name)
            queue.append(rel_name)

    for rel_name, desc in relations.items():
        if _is_direct_citation_feeder(rel_name, desc, deferred):
            _enqueue(rel_name)

    while queue:
        cur = queue.popleft()
        for neighbor in _citation_feeder_neighbors(cur, relations[cur]):
            _enqueue(neighbor)

    return sorted(feeders)


def _transitive_identity(relations: Mapping[str, RelationDescriptor], name: str) -> str:
    order = refresh_order(relations, name)
    nodes = [
        [n, _descriptor_identity(relations[n])]
        for n in order
    ]
    if any(relations[n].meta.get("uses_citations") for n in order):
        seen = set(order)
        for feeder in _citation_feeder_names(relations):
            if feeder not in seen:
                nodes.append([feeder, _descriptor_identity(relations[feeder])])
    return hashlib.sha256(json.dumps(nodes, separators=(",", ":")).encode("utf-8")).hexdigest()


def _attachments_registry(relations: Mapping[str, RelationDescriptor]) -> tuple[str, dict[str, dict[str, Any]]] | None:
    for reg in ("_laceleaf_attachments", "_laceleaf_remote_meta"):
        desc = relations.get(reg)
        raw = desc.meta.get("attachments") if desc is not None else None
        if isinstance(raw, Mapping):
            return reg, {str(k): dict(v) for k, v in raw.items() if isinstance(v, Mapping)}
    return None


def _fetch_edition_relations(
    alias: str, att: Mapping[str, Any], ed_id: str,
) -> tuple[Mapping[str, Any], Mapping[str, Any]] | None:
    url = att.get("url")
    if not isinstance(url, str):
        return None
    from ..sources import remote

    try:
        manifest = remote.edition_manifest(url, att.get("endpoint"), ed_id)
    except Exception as exc:
        code = exc.code if isinstance(exc, LaceleafError) and exc.code == "corrupt_blob" else "unreachable"
        raise LaceleafError(code, f"edition {ed_id[:12]} of {url} ({alias!r}) cannot be read: {exc}") from None
    read_sec = manifest["read"]
    return (
        cast(Mapping[str, Any], read_sec["relations"]),
        cast(Mapping[str, Any], read_sec.get("status_relations") or {}),
    )


def _attached_rel_map(
    alias: str, att: Mapping[str, Any], ed_id: str, *, core: Core | None = None,
) -> tuple[Mapping[str, Any], Mapping[str, Any]] | None:
    if core is None:
        return _fetch_edition_relations(alias, att, ed_id)
    from ..sources import attach

    st = attach._state(core)
    if ed_id in st.reads and ed_id in st.status_reads and alias not in st.errors:
        return st.reads[ed_id], st.status_reads[ed_id]
    try:
        fetched = _fetch_edition_relations(alias, att, ed_id)
    except LaceleafError as exc:
        st.errors[alias] = (exc.code, str(exc))
        raise
    if fetched is not None:
        rel_map, status_map = fetched
        st.reads[ed_id] = dict(rel_map)
        st.status_reads[ed_id] = dict(status_map)
        st.errors.pop(alias, None)
    return fetched


def _attached_relation_identity(
    relations: Mapping[str, RelationDescriptor],
    name: str,
    *,
    core: Core | None = None,
) -> str | None:
    """Return a content identity `(alias, rel, edition)` for an attached relation, or None if absent."""
    alias, dot, rel = name.partition(".")
    if not dot or not rel:
        return None
    reg_info = _attachments_registry(relations)
    att = reg_info[1].get(alias) if reg_info is not None else None
    ed_id = att.get("edition") if isinstance(att, Mapping) else None
    if not isinstance(att, Mapping) or not isinstance(ed_id, str) or not ed_id:
        return None
    fetched = _attached_rel_map(alias, att, ed_id, core=core)
    if fetched is None or (rel not in fetched[0] and rel not in fetched[1]):
        return None
    payload = ["attached", alias, rel, ed_id]
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode("utf-8")).hexdigest()


def _input_identity(
    relations: Mapping[str, RelationDescriptor],
    name: str,
    *,
    core: Core | None = None,
) -> str | None:
    if name in relations:
        return _transitive_identity(relations, name)
    return _attached_relation_identity(relations, name, core=core)


def pin_inputs(
    rev: Revision,
    *,
    sources: Sequence[str],
    references: Sequence[str] = (),
    core: Core | None = None,
) -> InputPin:
    """Capture exact input identities from a pinned `Revision` for equality validation at publish time.

    Direct base sources (`keyed`, `files`, `derived`) retain per-unit acceptance via live
    `input_unit_ref` checks; driving views and named references pin their full transitive input identity.
    """
    src_tuple = tuple(dict.fromkeys(sources))
    ref_tuple = tuple(dict.fromkeys(references))
    identities: dict[str, str] = {}
    for src in src_tuple:
        if src not in rev.relations:
            if _attached_relation_identity(rev.relations, src, core=core) is not None:
                raise LaceleafError(
                    "invalid_argument",
                    f"attached relation {src!r} can only be used as a reference=, not as an over= driving source",
                )
            raise LaceleafError("unknown_name", f"pinned input {src!r} does not exist")
        identities[src] = _transitive_identity(rev.relations, src)
    for rname in ref_tuple:
        if rname in identities:
            continue
        ident = _input_identity(rev.relations, rname, core=core)
        if ident is None:
            raise LaceleafError("unknown_name", f"pinned input {rname!r} does not exist")
        identities[rname] = ident

    pinned_ids: dict[str, str] = {rname: identities[rname] for rname in ref_tuple}
    for src in src_tuple:
        if rev.relations[src].policy == "view":
            pinned_ids[src] = identities[src]
    source_ids = {src: identities[src] for src in src_tuple}
    return InputPin(
        revision=rev.revision,
        sources=src_tuple,
        references=ref_tuple,
        pinned_identities=pinned_ids,
        source_identities=source_ids,
    )


_PRIVATE_FILES_META_KEYS = frozenset({"root", "sync_root", "stat_cache"})


def export_static_manifest(rev: Revision) -> dict[str, Any]:
    """Produce a standalone static public manifest dict from one pinned `Revision`."""
    rels: dict[str, Any] = {}
    for name, desc in sorted(rev.relations.items()):
        if name.startswith("_file_meta__") or desc.meta.get("file_meta_for"):
            continue
        meta = dict(desc.meta)
        if desc.policy == "files" or name.startswith("_files__"):
            meta = {
                k: v
                for k, v in meta.items()
                if k not in _PRIVATE_FILES_META_KEYS and not k.startswith("source:")
            }
        rels[name] = {
            "name": desc.name,
            "kind": public_kind(desc) or "internal",
            "policy": desc.policy,
            "schema": [[c, t] for c, t in desc.schema],
            "keys": list(desc.keys),
            "cite_columns": list(desc.cite_columns),
            "parts": list(desc.parts),
            "dependencies": list(desc.dependencies),
            "meta": meta,
        }
    return {"format": 2, "revision": rev.revision, "relations": rels}
