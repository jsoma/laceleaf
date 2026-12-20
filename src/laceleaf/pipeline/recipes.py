"""Recipes and projects: what to compute, and what each project calls it.

A project is a DuckDB schema. A child's schema is `<parent>__<name>`, so two parents' children with one name
stay apart. `files`: a SELECT returning the file paths in this project; the project's recipes run only over
those files (and over the files its ancestors list too). The root project is `main`, where `b.define()` puts
recipes.

A recipe is a tool (its name, code and settings), the rows it runs over (`over`, a SELECT or a splitter
declaration), an optional `where` and the names it reads: its `using` and `reference`, and the relations its SQL
reads, which the core finds by binding that SQL in the project's catalog. A project binds names to recipe ids. A
name it does not bind is read from its parent, live, until the project first writes something that reads it: a
define(), or a refresh() of a stage that reads it. That write pins the binding here, so a parent's later change
reaches only projects that had not used the name yet.

Results live in one layer per recipe, resolved inputs and project files, `<name>_<hash>`, so the same recipe over
the same inputs is computed once for every project that sees the same files. Every name a project sees is a
catalog view, `<project>.<name>` (`<name>` at the root): empty with the declared columns until its first refresh,
then the rows of the layer it ran, failed units aside; after a redefinition it keeps the last layer whose run settled
every unit until a run of the new layer does. The recipe state is one internal catalog record, so snapshots,
restore and published editions carry it with the relations.
"""
from __future__ import annotations

import copy
import weakref
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from graphlib import TopologicalSorter
from typing import TYPE_CHECKING, Any

import duckdb

from ..core.dep_cache import extract_sql_dependencies
from ..core.engine import (
    dependents,
    duckdb_evidence_ref,
    duckdb_ref,
    evidence_name,
    public_kind,
    refresh_order,
    resolve_name,
)
from ..core.spec import ConfiguredTool, ReferenceSpec, ToolTarget, normalize_reference_spec, takes_selection
from ..errors import LaceleafError
from ..schema import FILES, SETTLED, UnitState, arrow_to_duck, check_name, col_arrow_type, digest, empty_select, lit, q
from ..storage.catalog import RelationDescriptor, Revision, Transaction
from ..storage.handles import _meta, _relation_bucket
from ..storage.refs import ENTITY_SQL
from ..storage.status_sql import STATUS_TYPES, unit_state_sql
from . import recipe_tools, scopes
from .plan import relation_name

if TYPE_CHECKING:
    from ..bucket import Bucket
    from ..relation import Relation

ROOT = "main"
STATE = "_laceleaf_recipes"
_FILE_ENTITY = r"'^([^:]+:[0-9a-f]+(?:_[0-9]+)?)'"


class _Unchanged(Exception):
    """Aborts a write that would change nothing, so the catalog revision stays put."""


class Ctx:
    """One operation's view of the catalog: the recipe state at one revision, each binding worked out once."""

    def __init__(self, bucket: Bucket, rev: Revision) -> None:
        self.bucket, self.rev = bucket, rev
        self.relations = dict(rev.relations)
        found = self.relations.get(STATE)
        meta = found.meta if found is not None else {}
        self.state: dict[str, Any] = {
            k: copy.deepcopy(meta.get(k) or {}) for k in ("projects", "recipes", "published", "runs", "scopes")
        }
        self.stored = copy.deepcopy(self.state)
        self.touched = False
        self.known = {physical(p) for p in bucket.core.registered_projects(rev)}
        self.memo: dict[tuple[Any, ...], Any] = {}

    @property
    def projects(self) -> dict[str, dict[str, Any]]:
        return self.state["projects"]

    @property
    def recipes(self) -> dict[str, dict[str, Any]]:
        return self.state["recipes"]

    @property
    def published(self) -> dict[str, dict[str, str]]:
        return self.state["published"]

    def remember(self, key: tuple[Any, ...], compute: Callable[[], Any]) -> Any:
        if key not in self.memo:
            try:
                self.memo[key] = compute()
            except LaceleafError as e:
                self.memo[key] = e
        found = self.memo[key]
        if isinstance(found, LaceleafError):
            raise LaceleafError(found.code, str(found))
        return found

    def reload(self) -> None:
        self.relations = dict(self.rev.relations)
        self.memo.clear()


@contextmanager
def reading(bucket: Bucket) -> Iterator[Ctx]:
    with bucket.core._read_rev() as rev:
        yield Ctx(bucket, rev)


@contextmanager
def writing(bucket: Bucket) -> Iterator[tuple[Ctx, Transaction]]:
    """A write transaction over the recipe state; it saves the state and the stage views, and commits nothing
    when nothing changed."""
    try:
        with bucket.core.transaction() as tx:
            ctx = Ctx(bucket, tx)
            yield ctx, tx
            save(ctx, tx)
            if not ctx.touched:
                raise _Unchanged
    except _Unchanged:
        pass


def save(ctx: Ctx, tx: Transaction) -> None:
    """Write the recipe state if it changed, then make the stage views match it."""
    if ctx.state != ctx.stored:
        tx.set_relation(RelationDescriptor(name=STATE, schema=(), policy="keyed", parts=(),
                                           meta={"internal": True, **copy.deepcopy(ctx.state)}))
        ctx.stored = copy.deepcopy(ctx.state)
        ctx.touched = True
        ctx.reload()
    if sync_views(ctx, tx):
        ctx.touched = True


# ---- names -------------------------------------------------------------------------------------------------

def public(ns: str) -> str:
    """A project's dotted path (`alice.housing`); its schema, `alice__housing`, stays internal."""
    return ns.replace("__", ".")


def physical(path: str) -> str:
    return path.replace(".", "__")


def dotted(ns: str) -> str | None:
    return None if ns == ROOT else public(ns)


def target(ns: str, name: str) -> str:
    return name if ns == ROOT else f"{public(ns)}.{name}"


def parent(ns: str) -> str | None:
    return None if ns == ROOT or "__" not in ns else ns.rpartition("__")[0]


def entry(ctx: Ctx, ns: str) -> dict[str, Any]:
    found = ctx.projects.get(ns)
    if found is not None:
        return found
    if ns == ROOT or ns in ctx.known:
        return {"names": {}, "local": []}
    raise LaceleafError("unknown_name", f"there is no project named {public(ns)!r} in this bucket")


def _own(ctx: Ctx, ns: str) -> dict[str, Any]:
    entry(ctx, ns)
    return ctx.projects.setdefault(ns, {"names": {}, "local": []})


def chain(ctx: Ctx, ns: str) -> list[str]:
    """`ns` and its ancestors, nearest first."""
    out = [ns]
    while (up := parent(out[-1])) is not None:
        out.append(up)
    return out


def resolve(ctx: Ctx, ns: str, name: str) -> str | None:
    """The recipe id `name` means in `ns`: its own binding, else its nearest ancestor's, as they are now."""
    return next((str(entry(ctx, n)["names"][name]) for n in chain(ctx, ns) if name in entry(ctx, n)["names"]), None)


def visible(ctx: Ctx, ns: str) -> list[str]:
    return list(dict.fromkeys(name for n in chain(ctx, ns) for name in entry(ctx, n)["names"]))


def namespaces(ctx: Ctx) -> list[str]:
    return [ROOT, *sorted(ctx.known)]


def parse_target(ctx: Ctx, text: object) -> tuple[str, str]:
    """`"<project path>.<name>"` (`"alice.housing.names"`), or a root recipe's `"<name>"`, as (project, name);
    refuses an unknown one."""
    if not isinstance(text, str):
        raise LaceleafError("invalid_argument", f"a target is a string like 'desk.names', not {text!r}")
    ns, _, name = text.rpartition(".")
    ns = physical(ns) if ns else ROOT
    if (ns != ROOT and ns not in ctx.known) or resolve(ctx, ns, name) is None:
        raise LaceleafError("unknown_name", f"there is no recipe named {text!r} in this bucket")
    return ns, name


def label(ctx: Ctx, ns: str, name: str) -> str:
    """A stage's name in plans: the nearest project that defines this very recipe, else `ns` itself."""
    rid = resolve(ctx, ns, name)
    for n in chain(ctx, ns):
        e = entry(ctx, n)
        if name in e["local"] and e["names"].get(name) == rid:
            return target(n, name)
    return target(ns, name)


def parallel_for(ctx: Ctx, ns: str, name: str) -> int:
    """The `parallel=` of recipe `name` in `ns`: from the nearest project that defines this very recipe, else 1."""
    rid = resolve(ctx, ns, name)
    for n in chain(ctx, ns):
        e = entry(ctx, n)
        if name in e["local"] and e["names"].get(name) == rid:
            return int((e.get("parallel") or {}).get(name) or 1)
    return 1


def reference_spec(rec: dict[str, Any]) -> tuple[list[str], dict[str, tuple[str, str]]]:
    """A recipe's `reference` names in order, and the `(unit column, reference column)` of each keyed one."""
    entries = rec.get("reference") or ()
    return [n for n, _ in entries], {n: (str(k[0]), str(k[1])) for n, k in entries if k is not None}


# ---- what a recipe reads -----------------------------------------------------------------------------------

def _ref(name: str, relations: Mapping[str, RelationDescriptor] | None = None) -> str:
    if "." not in name:
        return q(name)
    return duckdb_ref(name, relations.get(name) if relations is not None else None)


def over_text(over: str | dict[str, Any], relations: Mapping[str, RelationDescriptor] | None = None) -> str:
    """The SELECT a recipe's `over` reads: its SQL, or a splitter declaration's source and chunk `where=`."""
    if isinstance(over, str):
        return over
    source = str(over["source"])
    sql = f"SELECT * FROM {_ref(source, relations)}" if relation_name(source) else source
    return f"SELECT * FROM ({sql}) WHERE (\n{over['where']}\n)" if over.get("where") else sql


def _rows_shape(over: str | dict[str, Any]) -> str:
    """SQL with the columns of the rows a recipe's `where=` filters: its SQL, or a splitter's columns, no rows."""
    from ..sources.splitters import _chunks_sql, _clips_sql, _pages_sql

    if isinstance(over, str):
        return over
    files = f"({empty_select(FILES)})"
    if over["split"] == "chunks":
        text = "(SELECT NULL::VARCHAR AS unit_ref, NULL::VARCHAR AS chunk_field, NULL::VARCHAR AS text WHERE false)"
        return _chunks_sql(text, int(over["chars"]), int(over["overlap"]))
    if over["split"] == "pages":
        return _pages_sql(files)
    return _clips_sql(files, round(float(over["seconds"]) * 1_000_000))


def bind(ctx: Ctx, sql: str, ns: str) -> tuple[str, tuple[str, ...], tuple[tuple[str, str], ...]]:
    """The SQL as the core binds it in `ns`'s catalog: names qualified, the relations it reads, its columns."""
    def compute() -> tuple[str, tuple[str, ...], tuple[tuple[str, str], ...]]:
        try:
            _, bound, deps, _, schema, _ = extract_sql_dependencies(ctx.bucket.core, ctx.rev, sql, project=dotted(ns))
        except LaceleafError as e:
            text = str(e)
            code = "read_only" if "single SELECT" in text else "unknown_name" if "Catalog Error" in text else "invalid_sql"
            raise LaceleafError(code, f"the SQL does not bind in {public(ns)!r}: {text}") from None
        return bound, deps, schema

    return ctx.remember(("bind", ns, sql), compute)  # type: ignore[no-any-return]


def sql_reads(ctx: Ctx, ns: str, rec: dict[str, Any]) -> list[str]:
    """The catalog relations a recipe's `over` and `where=` read in `ns`."""
    found = list(bind(ctx, over_text(rec["over"], ctx.relations), ns)[1])
    if rec["where"]:
        found += bind(ctx, f"SELECT * FROM (\n{_rows_shape(rec['over'])}\n) s WHERE (\n{rec['where']}\n)", ns)[1]
    return list(dict.fromkeys(found))


def stage_of(ctx: Ctx, relation: str) -> tuple[str, str] | None:
    """The `(project, name)` whose view `relation` is, or None for any other relation."""
    found = ctx.relations.get(relation)
    stage = found.meta.get("stage") if found is not None else None
    return (str(stage[0]), str(stage[1])) if isinstance(stage, list) else None


def deps(ctx: Ctx, ns: str, rid: str) -> list[tuple[str, str]]:
    """The stages a recipe in `ns` reads, as `(project, name)`: its `using` and `reference`, then its SQL's."""
    def compute() -> list[tuple[str, str]]:
        rec = ctx.recipes[rid]
        found = [(ns, u) for u in [*rec["using"], *reference_spec(rec)[0]] if resolve(ctx, ns, u) is not None]
        found += [s for r in sql_reads(ctx, ns, rec) if (s := stage_of(ctx, r)) is not None]
        return list(dict.fromkeys(found))

    return list(ctx.remember(("deps", ns, rid), compute))


def project_files(ctx: Ctx, ns: str) -> list[str]:
    return [str(entry(ctx, n)["files"]) for n in chain(ctx, ns) if entry(ctx, n).get("files")]


def layer(ctx: Ctx, ns: str, name: str, _stack: tuple[str, ...] = ()) -> str:
    """The layer `name` stands for in `ns`: one per recipe id and the layers its inputs resolve to, shared by
    every project, whatever files it lists; each project reads the rows of its own files. A grouped recipe in a
    project that lists files has a layer per such project."""
    here = target(ns, name)
    if here in _stack:
        raise LaceleafError("invalid_argument", f"recipes {' -> '.join((*_stack, here))} depend on each other")

    def compute() -> str:
        rid = resolve(ctx, ns, name)
        if rid is None:
            raise LaceleafError("unknown_name", f"project {public(ns)!r} has no recipe named {name!r}")
        try:
            reads = deps(ctx, ns, rid)
        except LaceleafError as e:
            raise LaceleafError(e.code, f"recipe {here!r} cannot bind: {e.message}") from e
        ups = sorted((d if home == ns else target(home, d), layer(ctx, home, d, (*_stack, here))) for home, d in reads)
        # a group's rows name no file, so the files a project lists cannot pick its groups out of a shared layer:
        # each scope groups into a layer of its own
        owners = [n for n in chain(ctx, ns) if entry(ctx, n).get("files")] if ctx.recipes[rid].get("group_by") else []
        return f"{name}_{digest(rid, ups, owners)}" if owners else f"{name}_{digest(rid, ups)}"

    return str(ctx.remember(("layer", ns, name), compute))


def order(ctx: Ctx, pairs: Sequence[tuple[str, str]]) -> list[tuple[str, str]]:
    """`pairs` with every stage they read, upstream first. Projects that share a layer each add their units to
    it, so a stage reading it comes after every one of them here."""
    found: list[tuple[str, str]] = []

    def visit(ns: str, name: str) -> None:
        if (ns, name) not in found:
            layer(ctx, ns, name)   # refuses a cycle
            for home, d in deps(ctx, ns, str(resolve(ctx, ns, name))):
                visit(home, d)
            found.append((ns, name))

    for ns, name in pairs:
        visit(ns, name)
    makers: dict[str, list[tuple[str, str]]] = {}
    for ns, name in found:
        makers.setdefault(layer(ctx, ns, name), []).append((ns, name))
    out: list[tuple[str, str]] = []

    def place(ns: str, name: str) -> None:
        if (ns, name) not in out:
            for home, d in deps(ctx, ns, str(resolve(ctx, ns, name))):
                for maker in makers[layer(ctx, home, d)]:
                    place(*maker)
            out.append((ns, name))

    for ns, name in found:
        place(ns, name)
    return out


def own(ctx: Ctx) -> list[tuple[str, str]]:
    """Every name some project binds itself (defined or pinned): what `refresh()` with no targets brings up."""
    return [(ns, name) for ns, e in ctx.projects.items() for name in e["names"]]


def pin(ctx: Ctx, pairs: Sequence[tuple[str, str]]) -> None:
    """Bind in each project what its stages resolve to now."""
    for ns, name in order(ctx, pairs):
        names = _own(ctx, ns)["names"]
        if name not in names:
            names[name] = resolve(ctx, ns, name)


# ---- the rows a stage runs over ------------------------------------------------------------------------------

def _source_lineage_edges(
    rels: dict[str, RelationDescriptor],
    roots: Sequence[str],
    *,
    exclude_roots: bool = False,
) -> tuple[list[str], bool]:
    """`(edge_selects, has_made_docs)` for derived layers and made-document collections in the true source
    lineage of `roots`, excluding internal probes/status and `using`/`reference` side tables."""
    root_set = set(roots)
    seen: set[str] = set()
    stack = list(roots)
    derived_layers: set[str] = set()
    made_doc_edges: set[tuple[str, str]] = set()
    while stack:
        name = stack.pop()
        if name in seen or name not in rels:
            continue
        seen.add(name)
        desc = rels[name]
        if (
            name.startswith(("_probe__", "_probe_in__", "_status__", "_scopes__", "_laceleaf"))
            or desc.meta.get("status_for")
            or desc.meta.get("scopes_for")
        ):
            continue
        made_for = desc.meta.get("made_for")
        if isinstance(made_for, str) and made_for in rels:
            made_col = desc.meta.get("made_col")
            owner = rels[made_for]
            owner_cols = dict(owner.schema)
            if (
                isinstance(made_col, str)
                and made_col in owner_cols
                and "input_unit_ref" in owner_cols
                and not (exclude_roots and name in root_set)
            ):
                made_doc_edges.add((made_for, made_col))
            stack.append(made_for)
            continue
        if desc.policy == "derived":
            if (not exclude_roots or name not in root_set) and "input_unit_ref" in dict(desc.schema):
                derived_layers.add(name)
            raw_sources = desc.meta.get("sources")
            ups: Sequence[str] = (
                [str(s) for s in raw_sources] if isinstance(raw_sources, list) else desc.dependencies
            )
            stack.extend(ups)
            continue
        if desc.policy == "view":
            stack.extend(desc.dependencies)
    branches = [
        f"SELECT unit_ref, input_unit_ref AS up FROM {duckdb_ref(n, rels[n])} WHERE input_unit_ref IS NOT NULL"
        for n in sorted(derived_layers)
    ]
    branches.extend(
        f"SELECT {q(col)} AS unit_ref, input_unit_ref AS up FROM {duckdb_ref(owner, rels[owner])} "
        f"WHERE {q(col)} IS NOT NULL AND input_unit_ref IS NOT NULL"
        for owner, col in sorted(made_doc_edges)
    )
    return branches, bool(made_doc_edges)


def _files_condition(ctx: Ctx, selected: str, ref: str, roots: Sequence[str]) -> str:
    """SQL that holds when the unit `ref` traces back, through the layers `roots` are built from, to a file the
    `selected` paths name, or to no file at all (a table row)."""
    rels = ctx.relations
    files = [n for n, d in rels.items() if public_kind(d) == "collection"]
    entity = ENTITY_SQL.format("unit_ref")
    none = "SELECT NULL::VARCHAR WHERE false"
    allowed = " UNION ALL ".join(f"SELECT {entity} FROM {duckdb_ref(f, rels[f])} WHERE file IN (SELECT file FROM (\n{selected}\n))"
                                 for f in files) or none
    home_lits = [lit(f"_files__{f}" if f"_files__{f}" in rels else f) for f in files]

    def direct(unit: str) -> str:
        not_home = f"split_part({unit}, ':', 1) NOT IN ({', '.join(home_lits)})" if home_lits else "TRUE"
        return f"({not_home} OR regexp_extract({unit}, {_FILE_ENTITY}, 1) IN ({allowed}))"

    exclude_roots = ref == "l.input_unit_ref" or ref.endswith(".input_unit_ref") or ref == "input_unit_ref"
    edge_branches, has_made_docs = _source_lineage_edges(rels, roots, exclude_roots=exclude_roots)
    if not edge_branches:
        return direct(ref)
    edges = " UNION ALL ".join(edge_branches)
    key = f"coalesce(file_ref({ref}), chunk_parent({ref}), region_parent({ref}), {ref})"
    walk = (f"WITH RECURSIVE e AS MATERIALIZED ({edges}), w(start, cur) AS (SELECT unit_ref, up FROM e UNION "
            f"SELECT w.start, e.up FROM w JOIN e ON e.unit_ref = coalesce(file_ref(w.cur), chunk_parent(w.cur), region_parent(w.cur), w.cur)) "
            f"SELECT start FROM w WHERE coalesce(file_ref(cur), chunk_parent(cur), region_parent(cur), cur) NOT IN (SELECT unit_ref FROM e) "
            f"AND {direct('cur')}")
    then_expr = (
        f"(regexp_extract({ref}, {_FILE_ENTITY}, 1) IN ({allowed}) OR {key} IN ({walk}))"
        if has_made_docs
        else f"{key} IN ({walk})"
    )
    return f"(CASE WHEN {key} IN (SELECT unit_ref FROM ({edges})) THEN {then_expr} ELSE {direct(ref)} END)"


def scoped_rows(ctx: Ctx, ns: str, made: str) -> str:
    """The rows of layer `made` that come from the files project `ns` (and its ancestors) list."""
    desc = ctx.relations.get(made)
    made_ref = duckdb_ref(made, desc)
    current = desc.meta.get("group_current_sql") if desc is not None and desc.meta.get("selection") else None
    if isinstance(current, str) and project_files(ctx, ns):
        # a group row carries `_group:g<key>.<members>`, not a file: it shows while its group is still made from the
        # project's files (an edited member keeps it shown until refresh; a dropped file's group goes at once)
        stable = "split_part({}, '.', 1)"
        return (f"SELECT l.* FROM {made_ref} l WHERE {stable.format('l.input_unit_ref')} IN "
                f"(SELECT {stable.format('unit_ref')} FROM ({current}))")
    conds = [_files_condition(ctx, f, "l.input_unit_ref", [made]) for f in project_files(ctx, ns)]
    return f"SELECT l.* FROM {made_ref} l" + (f" WHERE {' AND '.join(conds)}" if conds else "")


def selection(ctx: Ctx, ns: str, name: str) -> str | Relation:
    """What a stage runs over now: its `over` narrowed by `where=` and the project's files. A splitter
    declaration is made anew over the bucket as it is now. In SQL, a stage of this project reads the current
    layer of that stage; everything else binds in the project's catalog."""
    from ..sources.splitters import from_declaration

    rec = ctx.recipes[str(resolve(ctx, ns, name))]
    reads = sql_reads(ctx, ns, rec)
    same = list(dict.fromkeys(s[1] for r in reads if (s := stage_of(ctx, r)) is not None and s[0] == ns))
    roots = [layer(ctx, ns, n) for n in same] + [r for r in reads if (s := stage_of(ctx, r)) is None or s[0] != ns]
    conds = [f"(\n{rec['where']}\n)"] if rec["where"] else []
    if isinstance(rec["over"], dict):
        conds += [_files_condition(ctx, f, "unit_ref", roots) for f in project_files(ctx, ns)]
        rows = from_declaration(ctx.bucket, rec["over"])
        return rows.filter(" AND ".join(conds)) if conds else rows
    conds += [_files_condition(ctx, f, "s.unit_ref", roots) for f in project_files(ctx, ns)]
    ctes = ", ".join(f"{q(n)} AS ({scoped_rows(ctx, ns, layer(ctx, ns, n))})" for n in same)
    sql = (f"WITH {ctes}\n" if ctes else "") + f"SELECT s.* FROM (\n{rec['over']}\n) s" + (
        f"\nWHERE {' AND '.join(conds)}" if conds else "")
    return bind(ctx, sql, ns)[0]


# ---- what each project shows -----------------------------------------------------------------------------------

def shown(ctx: Ctx, ns: str, name: str) -> str | None:
    """The layer `name` in `ns` shows, while it exists: the one its last refresh ran, unless that run left units
    failed or waiting and an earlier layer was shown, falling back to the materialized layer for the current
    definition when shared/inherited across projects."""
    found = ctx.published.get(ns, {}).get(name)
    if found is not None and found in ctx.relations:
        return found
    try:
        made = layer(ctx, ns, name)
    except LaceleafError:
        return None
    return made if made in ctx.relations else None


def _live_selection_info(ctx: Ctx, ns: str, name: str, made: str | None) -> tuple[str, tuple[str, ...]] | None:
    """Bound live selection SQL and its catalog dependencies for a non-grouped SQL-backed stage."""
    rid = resolve(ctx, ns, name)
    rec = ctx.recipes.get(rid) if rid is not None else None
    made_desc = ctx.relations.get(str(made)) if made is not None else None
    if (
        rec is None
        or isinstance(rec["over"], dict)
        or rec.get("group_by")
        or (made_desc is not None and made_desc.meta.get("selection"))
    ):
        return None
    try:
        sel = selection(ctx, ns, name)
        sel_sql = sel if isinstance(sel, str) else None
        if sel_sql is None:
            return None
        _, sel_deps, sel_schema = bind(ctx, sel_sql, ns)
        if not any(c.lower() == "unit_ref" for c, _ in sel_schema):
            return None
        if made_desc is not None:
            raw_sources = made_desc.meta.get("sources")
            made_sources = {str(s) for s in raw_sources} if isinstance(raw_sources, list) else set()
            if made_sources:
                sel_transitive = {a for d in sel_deps if d in ctx.relations for a in refresh_order(ctx.relations, d)}
                if made_sources.isdisjoint(sel_transitive):
                    return None
        return sel_sql, sel_deps
    except LaceleafError:
        return None


def _live_selection_sql(ctx: Ctx, ns: str, name: str, made: str | None) -> str | None:
    """Bound live selection SQL for a non-grouped SQL-backed stage, or None when not applicable or unbound."""
    info = _live_selection_info(ctx, ns, name, made)
    return info[0] if info is not None else None


def publish(ctx: Ctx, tx: Transaction, ns: str, name: str, made: str) -> None:
    prev_scope = ctx.state["scopes"].get(ns, {}).get(name)
    if (
        isinstance(prev_scope, dict)
        and isinstance((prev_made := prev_scope.get("layer")), str)
        and prev_made != made
    ):
        ctx.state["scopes"][ns].pop(name, None)
        if prev_made in tx.relations and scopes.tombstone_scope_tx(
            ctx.bucket.core, tx, prev_made, scope_kind=scopes.KIND_STAGE, owner=f"{ns}:{name}"
        ):
            ctx.touched = True
            ctx.reload()
    ctx.published.setdefault(ns, {})[name] = made
    info = _live_selection_info(ctx, ns, name, made)
    if info is not None:
        sel_sql, sel_deps = info
        backing = scopes.scopes_backing_name(made)
        has_backing = backing in ctx.relations
        low = sel_sql.lower()
        if "citations" in low or "cite_page" in low:
            targets: tuple[str, ...] | None = None
        else:
            targets = (*sel_deps, backing) if has_backing else sel_deps
        desired_sql = f"SELECT DISTINCT {_entity_sql('unit_ref')} AS entity FROM ({sel_sql}) WHERE unit_ref IS NOT NULL"
        computed = False
        delta = None
        try:
            with ctx.bucket.core._read_cursor(ctx.rev, project=dotted(ns), targets=targets) as con:
                delta = scopes.compute_stage_delta(
                    con, made, f"{ns}:{name}", desired_sql, has_backing=has_backing
                )
                computed = True
        except duckdb.Error:
            computed = False
        if computed:
            made_desc = tx.relations.get(made)
            if scopes.write_delta_tx(
                ctx.bucket.core,
                tx,
                made,
                delta,
                ensure_table=True,
                target_meta=(made_desc.meta if made_desc is not None else {}),
            ):
                ctx.touched = True
                ctx.reload()
            ctx.state["scopes"].setdefault(ns, {})[name] = {"layer": made}
    elif name in ctx.state["scopes"].get(ns, {}):
        old_scope = ctx.state["scopes"][ns].pop(name)
        if (
            isinstance(old_scope, dict)
            and isinstance((old_made := old_scope.get("layer")), str)
            and old_made in tx.relations
            and scopes.tombstone_scope_tx(
                ctx.bucket.core, tx, old_made, scope_kind=scopes.KIND_STAGE, owner=f"{ns}:{name}"
            )
        ):
            ctx.touched = True
            ctx.reload()


def record_run(ctx: Ctx, ns: str, name: str, made: str, failed: int, waiting: int) -> None:
    """Keep what the last refresh of `name` in `ns` left unsettled: its stage status reads it."""
    ctx.state["runs"].setdefault(ns, {})[name] = {"layer": made, "failed": failed, "waiting": waiting}


def _entity_sql(col: str) -> str:
    return f"CASE WHEN strpos({col}, '.') > 0 THEN {ENTITY_SQL.format(col)} ELSE {col} END"


def _stage_scope_subquery(ctx: Ctx, ns: str, name: str, made: str) -> str | None:
    """O(1) SQL subquery selecting entities held by stage `(ns, name)` on `made`, or None when not recorded."""
    backing = scopes.scopes_backing_name(made)
    if backing not in ctx.relations:
        return None
    backing_ref = f"main.{q(backing)}"
    scope_rec = ctx.state["scopes"].get(ns, {}).get(name)
    if isinstance(scope_rec, dict) and scope_rec.get("layer") == made:
        return (
            f"SELECT entity FROM {backing_ref} "
            f"WHERE scope_kind = {lit(scopes.KIND_STAGE)} AND owner = {lit(f'{ns}:{name}')}"
        )
    made_desc = ctx.relations.get(made)
    layer_scopes = made_desc.meta.get("scopes") if made_desc is not None else None
    ns_scope = layer_scopes.get(f"ns:{ns}") if isinstance(layer_scopes, dict) else None
    if isinstance(ns_scope, dict):
        return (
            f"SELECT entity FROM {backing_ref} "
            f"WHERE scope_kind = {lit(scopes.KIND_LAYER)} AND owner = {lit(f'ns:{ns}')}"
        )
    return None


def _status_row_sql(cols: Sequence[tuple[str, str]], given: Mapping[str, str], tail_sql: str) -> str:
    return "SELECT " + ", ".join(f"{given.get(c, f'NULL::{t}')} AS {q(c)}" for c, t in cols) + tail_sql


def _scope_or_cond(base_cond: str, scope_subquery: str | None) -> str:
    if not scope_subquery:
        return base_cond
    return f"({base_cond} OR {_entity_sql('s.unit_ref')} IN ({scope_subquery}))"


def _runner_status_where_and_state(
    ctx: Ctx,
    ns: str,
    name: str,
    made: str,
    *,
    held: bool,
    live_selection: bool,
    cur_overlay: str | None,
) -> tuple[list[str], str | None]:
    files_conds = [_files_condition(ctx, f, "s.unit_ref", [made]) for f in project_files(ctx, ns)]
    files_cond = " AND ".join(files_conds) if files_conds else None
    scope_subquery = _stage_scope_subquery(ctx, ns, name, made)
    conds: list[str] = []
    if cur_overlay is not None:
        conds.append(
            f"{_entity_sql('s.unit_ref')} NOT IN ("
            f"SELECT {_entity_sql('c.unit_ref')} FROM main.{q(f'{cur_overlay}_status')} c "
            f"WHERE c.unit_ref IS NOT NULL AND c.last_attempt IN ({_RETRY_HELD}))"
        )
    if held:
        if files_cond is not None:
            conds.append(_scope_or_cond(files_cond, scope_subquery))
        return conds, lit(UnitState.OUT_OF_DATE)
    if not live_selection:
        if files_cond is not None:
            conds.append(files_cond)
        return conds, None
    sel_sql = _live_selection_sql(ctx, ns, name, made)
    if sel_sql is not None:
        in_live = f"s.unit_ref IN (SELECT unit_ref FROM ({sel_sql}) WHERE unit_ref IS NOT NULL)"
        state = unit_state_sql(
            "s", stale_sql=f"s.unit_ref IS NOT NULL AND NOT ({in_live})", has_results=_HAS_SETTLED
        )
        if scope_subquery is not None:
            conds.append(_scope_or_cond(in_live, scope_subquery))
        elif files_cond is not None:
            conds.append(files_cond)
        return conds, state
    if files_cond is not None:
        conds.append(_scope_or_cond(files_cond, scope_subquery))
        if scope_subquery is not None:
            return conds, unit_state_sql(
                "s", stale_sql=f"s.unit_ref IS NOT NULL AND NOT ({files_cond})", has_results=_HAS_SETTLED
            )
    return conds, None


def _cur_runner_overlay_sql(
    ctx: Ctx,
    ns: str,
    cur: str,
    cur_runner: RelationDescriptor,
    cols: Sequence[tuple[str, str]],
) -> str:
    cur_types = dict(cur_runner.schema)
    cur_conds = [f"c.last_attempt IN ({_RETRY_HELD})"]
    cur_conds.extend(_files_condition(ctx, f, "c.unit_ref", [cur]) for f in project_files(ctx, ns))
    cur_given = {c: f"c.{q(c)}" for c, t in cols if cur_types.get(c) == t}
    cur_given["state"] = lit(UnitState.OUT_OF_DATE)
    return _status_row_sql(cols, cur_given, f" FROM main.{q(f'{cur}_status')} c WHERE {' AND '.join(cur_conds)}")


def _status_last_run_parts(
    ns: str,
    name: str,
    last: Mapping[str, Any],
    cols: Sequence[tuple[str, str]],
) -> list[str]:
    parts: list[str] = []
    for state_, n in ((UnitState.FAILED, last.get("failed")), (UnitState.WAITING, last.get("waiting"))):
        if n:
            note = f"{n} unit(s) {state_} in the last refresh of {target(ns, name)}"
            parts.append(_status_row_sql(cols, {"state": lit(state_), "last_attempt": lit(state_), "message": lit(note)}, ""))
    return parts


def status_view_sql(
    ctx: Ctx, ns: str, name: str, made: str | None, *, live_selection: bool = True
) -> tuple[str, list[str]]:
    """A stage's status, and its group keys: each unit of the layer it shows, kept to the project's files, from
    the runner's `<layer>_status` with its states (`nothing_found` for a call that returned no rows) and its
    trailing group-key columns, else the source units the shown layer holds rows for, done. When a prior layer is
    held after an upstream or recipe edit (`made != cur`), rows report `out_of_date` and any failed/waiting attempts
    on the current layer's `<cur>_status` overlay their held entities."""
    runner = ctx.relations.get(f"{made}_status") if made is not None else None
    try:
        cur = layer(ctx, ns, name)
    except LaceleafError:
        cur = None
    held = made is not None and cur is not None and made != cur
    cur_runner = ctx.relations.get(f"{cur}_status") if held else None
    keys = [str(k) for k in (runner.meta.get("group_keys") or ())] if runner is not None else []
    types = dict(runner.schema) if runner is not None else {}
    # The public status columns (the same before and after a refresh), then one trailing column per group key under
    # the runner's own name for it (a key named `state` is `state_1` there). The runner's view already holds each
    # group's latest attempt, so its internal columns stay behind.
    tail = [(str(c), str(t)) for c, t in runner.schema[-len(keys):]] if runner is not None and keys else []
    taken = {c.lower() for c, _ in tail}
    cols = [(c, str(types.get(c, t))) for c, t in _STATUS_COLUMNS if c.lower() not in taken] + tail

    parts = [_status_row_sql(cols, {}, " WHERE false")]
    last: Mapping[str, Any] = ctx.state["runs"].get(ns, {}).get(name) or {}
    if cur is not None and last.get("layer") != cur:
        last = {}
    if runner is not None:
        assert made is not None
        conds, state_override = _runner_status_where_and_state(
            ctx, ns, name, made, held=held, live_selection=live_selection, cur_overlay=(str(cur) if cur_runner is not None else None)
        )
        given = {c: f"s.{q(c)}" for c, _ in cols if c in types}
        if state_override is not None:
            given["state"] = state_override
        where_sql = f" WHERE {' AND '.join(conds)}" if conds else ""
        parts.append(_status_row_sql(cols, given, f" FROM main.{q(f'{made}_status')} s{where_sql}"))
        if cur_runner is not None:
            assert cur is not None
            parts.append(_cur_runner_overlay_sql(ctx, ns, cur, cur_runner, cols))
            last = {}
        elif last.get("layer") == made:
            last = {}
    elif made is not None:
        done = f"SELECT DISTINCT input_unit_ref FROM ({scoped_rows(ctx, ns, made)}) WHERE input_unit_ref IS NOT NULL"
        state_lit = lit(UnitState.OUT_OF_DATE if held else UnitState.DONE)
        parts.append(
            _status_row_sql(
                cols,
                {"unit_ref": "input_unit_ref", "state": state_lit, "last_attempt": lit(UnitState.DONE)},
                f" FROM ({done})",
            )
        )
    parts.extend(_status_last_run_parts(ns, name, last, cols))
    return " UNION ALL ".join(parts), keys


def broken(ctx: Ctx, ns: str, name: str) -> str | None:
    """Why the SQL of `name` in `ns` does not bind in the catalog as it is now, or None when it does."""
    try:
        sql_reads(ctx, ns, ctx.recipes[str(resolve(ctx, ns, name))])
    except LaceleafError as e:
        return f"recipe {target(ns, name)!r} does not bind: {e}"
    return None


# Recipe stage views guard their overlay on a settled stored state where the runner's views guard on `live`.
_HAS_SETTLED = f"s.state IN ({', '.join(lit(s) for s in SETTLED)})"
_RETRY_HELD = ", ".join(lit(s) for s in (UnitState.FAILED, UnitState.WAITING))   # an attempt that left results held
_STATUS_COLUMNS = tuple((c, STATUS_TYPES[c]) for c in (
    "unit_ref", "state", "made_by", "message", "last_attempt", "code", "ran_at", "tokens_in", "tokens_out", "cost",
    "model", "settings", "file", "page",
))
_EVIDENCE = "SELECT NULL::VARCHAR AS result_ref, NULL::VARCHAR AS label, NULL::VARCHAR AS cite WHERE false"


def _fixed_split_unit_keys(over: Any, file_unit_keys: Mapping[str, list[list[str]]]) -> list[list[str]] | None:
    if not isinstance(over, dict):
        return None
    split = over["split"]
    if split in ("pages", "clips", "frames") and not (split == "clips" and over.get("seconds") is None):
        return file_unit_keys["page" if split == "pages" else "clip"]
    if split == "regions" and isinstance(over.get("box"), list):
        return file_unit_keys["region"]
    return None


def _add_carried_rel(
    ctx: Ctx,
    rel: str,
    seen: set[str],
    units: list[list[list[str]]],
    tables: list[list[list[str]]],
    file_unit_keys: Mapping[str, list[list[str]]],
) -> None:
    desc = ctx.relations.get(rel)
    if desc is None or rel in seen:
        return
    seen.add(rel)
    if (stage := stage_of(ctx, rel)) is not None:
        units.append(carried_keys(ctx, *stage))
    elif public_kind(desc) == "collection":
        units.append(file_unit_keys["file"])
    elif desc.policy == "derived":
        units.append([list(k) for k in desc.meta.get("source_keys") or ()])   # type: ignore[union-attr]
    elif desc.policy == "view":
        for dep in desc.dependencies:
            _add_carried_rel(ctx, dep, seen, units, tables, file_unit_keys)
    else:
        types = dict(desc.schema)
        tables.append([[k, types.get(k, "VARCHAR")] for k in desc.keys])


def _merge_carried_homes(homes: Sequence[Sequence[Sequence[str]]], over: Any) -> list[list[str]]:
    from .plan import CHUNK_KEYS, REGION_KEYS, ROW_CLIP_KEYS

    out = [["source", "VARCHAR"]] if len(homes) > 1 else []
    for home in homes:
        for raw_key in home:
            key = list(raw_key)
            if key not in out:
                out.append(key)
    if not isinstance(over, dict):
        return out
    extra_keys = {"regions": REGION_KEYS, "clips": ROW_CLIP_KEYS}.get(over["split"], CHUNK_KEYS)
    seen_low = {k[0].lower() for k in out}
    return out + [k for k in extra_keys if k[0].lower() not in seen_low]


def _compute_carried_keys(ctx: Ctx, ns: str, name: str) -> list[list[str]]:
    from .plan import FILE_UNIT_KEYS

    rec = ctx.recipes[str(resolve(ctx, ns, name))]
    over = rec["over"]
    if rec.get("group_by"):
        shape = dict(bind(ctx, f"SELECT * FROM (\n{_rows_shape(over)}\n) s", ns)[2])
        return [[c, shape.get(c, "VARCHAR")] for c in rec["group_by"]]
    if (fixed_keys := _fixed_split_unit_keys(over, FILE_UNIT_KEYS)) is not None:
        return fixed_keys
    units: list[list[list[str]]] = []
    tables: list[list[list[str]]] = []
    seen: set[str] = set()
    source = over_text({**over, "where": None} if isinstance(over, dict) else over, ctx.relations)
    for rel in bind(ctx, source, ns)[1]:
        _add_carried_rel(ctx, rel, seen, units, tables, FILE_UNIT_KEYS)
    return _merge_carried_homes(units or tables, over)


def carried_keys(ctx: Ctx, ns: str, name: str) -> list[list[str]]:
    """`[column, type]` of the source keys a stage's rows carry: its group columns, the file unit keys of a
    splitter, or the keys of the relations its units come from (the tables' when no unit comes from a file or
    layer), after `source` when they come from more than one."""
    return list(ctx.remember(("keys", ns, name), lambda: _compute_carried_keys(ctx, ns, name)))


def _stage_cite_columns(ctx: Ctx, ns: str, name: str, made: str | None) -> tuple[str, ...]:
    if made is not None and made in ctx.relations:
        return tuple(ctx.relations[made].cite_columns)
    rec = ctx.recipes[str(resolve(ctx, ns, name))]
    explicit = tuple(str(c) for c, t in (rec.get("columns") or ()) if str(t) == "cite")
    if explicit:
        return explicit
    carried = {str(c) for c, _ in carried_keys(ctx, ns, name)}
    return () if "cite" in carried else ("cite",)


def declared_sql(ctx: Ctx, ns: str, name: str) -> str:
    """No rows, with the columns a refresh makes: carried source keys, the tool's columns, then laceleaf's own."""
    def duck(t: str) -> str:
        try:
            return arrow_to_duck(col_arrow_type(t))
        except LaceleafError:
            return "VARCHAR"

    rec = ctx.recipes[str(resolve(ctx, ns, name))]
    cols = {str(c): str(t) for c, t in carried_keys(ctx, ns, name)}
    cols.update({str(c): duck(str(t)) for c, t in rec.get("columns") or ()})
    cols["input_unit_ref"] = "VARCHAR"
    lowered = {c.lower() for c in cols}
    if "key" not in lowered:
        cols["key"] = "VARCHAR"
        lowered.add("key")
    explicit_cites = any(str(t) == "cite" for _, t in (rec.get("columns") or ()))
    if not explicit_cites and "cite" not in lowered:
        cols["cite"] = "VARCHAR[]"
    cols["unit_ref"] = "VARCHAR"
    return "SELECT " + ", ".join(f"NULL::{t} AS {q(c)}" for c, t in cols.items()) + " WHERE false"


# The catalog each Core last brought its stage views in line with. The views are a function of the relations and
# of what attached editions bind to, so a sync over the same of both would compute the same views and write nothing.
_VIEWS_SYNCED: weakref.WeakKeyDictionary[Any, tuple[dict[str, RelationDescriptor], tuple[Any, ...]]] = (
    weakref.WeakKeyDictionary()
)


def _attach_key(core: Any) -> tuple[Any, ...]:
    from ..sources import attach

    st = attach._state(core)
    return (
        sorted(st.pins.items()), sorted(st.errors), sorted(st.offline_views),
        tuple(name for name, *_ in st.overlays or ()),
    )


def sync_views(ctx: Ctx, tx: Transaction) -> bool:
    """Make the catalog views of every name each project sees match the recipe state (inside a write)."""
    core = ctx.bucket.core
    synced = _VIEWS_SYNCED.get(core)
    if synced is not None and synced[0] == ctx.relations and synced[1] == _attach_key(core):
        return False
    changed = _sync_views(ctx, tx)
    _VIEWS_SYNCED[core] = (dict(ctx.relations), _attach_key(core))
    return changed


def _sync_views(ctx: Ctx, tx: Transaction) -> bool:
    want: dict[str, tuple[str, dict[str, Any], tuple[str, ...]]] = {}
    for ns in namespaces(ctx):
        for name in visible(ctx, ns):
            here, stage = target(ns, name), [ns, name]
            if here in ctx.relations and "stage" not in ctx.relations[here].meta:
                continue   # a relation made after the recipe keeps its name; the recipe's view is not made
            made = shown(ctx, ns, name)
            rows = declared_sql(ctx, ns, name) if made is None else scoped_rows(ctx, ns, made)
            cites = _stage_cite_columns(ctx, ns, name, made)
            raw_bindings = ctx.relations[made].meta.get("bindings") if made is not None and made in ctx.relations else None
            made_bindings = copy.deepcopy(raw_bindings) if isinstance(raw_bindings, dict) and raw_bindings else None
            stage_meta: dict[str, Any] = {"public_kind": "layer", "stage": stage, "stage_bindings": made_bindings}
            want[here] = (rows, stage_meta, cites)
            cited = made is not None and bool(ctx.relations[made].cite_columns)
            status, keys = status_view_sql(ctx, ns, name, made)
            fallback_status, _ = status_view_sql(ctx, ns, name, made, live_selection=False)
            has_live = fallback_status != status
            status_meta: dict[str, Any] = {
                "internal": True,
                "stage": stage,
                "stage_fallback_sql": fallback_status if has_live else None,
                "stage_live_sql": status if has_live else None,
                "stage_fallback_active": False,
                **({"group_keys": keys} if keys else {}),
            }
            want[here + "_status"] = (status, status_meta, ())
            if cited:
                assert made is not None
                ev_ref = duckdb_evidence_ref(made, ctx.relations.get(made))
                evidence = (
                    f"SELECT * FROM {ev_ref} WHERE result_ref IN "
                    f"(SELECT unit_ref FROM ({scoped_rows(ctx, ns, made)}))"
                )
            else:
                evidence = _EVIDENCE
            want[evidence_name(here)] = (evidence, {"internal": True, "stage": stage}, ())
    changed = False
    for name in sorted(n for n, d in ctx.relations.items() if "stage" in d.meta and n not in want):
        if not dependents(ctx.relations, name):
            tx.drop_relation(name)
            changed = True
    for name, (sql, meta, cites) in want.items():
        old = ctx.relations.get(name)
        has_stage_bindings = "stage_bindings" in meta
        bindings_changed = has_stage_bindings and (
            old is None or old.meta.get("stage_bindings") != meta["stage_bindings"]
        )
        if old is None or old.meta.get("stage_sql") != sql or tuple(old.cite_columns) != cites or bindings_changed:
            extra_meta = {**meta, "stage_sql": sql}
            if bindings_changed:
                extra_meta["bindings"] = meta["stage_bindings"]
            ctx.bucket.core.save_view(
                name, sql, cite_columns=cites, _transaction=tx, meta_extra=extra_meta
            )
            changed = True
    if changed:
        ctx.reload()
    return changed


# ---- declaring -----------------------------------------------------------------------------------------------

class Unchanged:
    """The default of `project(files=)`: open the project with the files it has (none for a new one)."""

    def __repr__(self) -> str:
        return "UNCHANGED"


UNCHANGED = Unchanged()


def open_project(bucket: Bucket, name: str, parent_path: str | None, wanted: str | None | Unchanged) -> str:
    """Make (or keep) project `name` under `parent_path`; returns its schema. Other files replace its files, None
    clears them so it reads its parent's, and nothing is written when they are the same or UNCHANGED."""
    full_name, parent = bucket.core.resolve_project_path(name, parent=parent_path)
    if isinstance(wanted, Unchanged):
        projs = bucket.core.projects()
        if full_name in projs and projs[full_name].get("parent") == parent:
            return physical(full_name)
    bucket.writable()
    if not (wanted is None or isinstance(wanted, (str, Unchanged))):
        raise LaceleafError("invalid_argument", "files= is a SELECT of file paths, or None")
    full = physical(full_name)
    with reading(bucket) as ctx:
        if isinstance(wanted, str):
            bind(ctx, wanted, ROOT)
        if parent is None or physical(parent) in ctx.known:
            ctx.known.add(full)
            check_binding_names(ctx)
    full = physical(bucket.core.ensure_project(name, parent=parent_path))
    with writing(bucket) as (ctx, _):
        check_binding_names(ctx)
        if not isinstance(wanted, Unchanged) and entry(ctx, full).get("files") != wanted:
            _own(ctx, full)["files"] = wanted
    return full


def _declaration(
    bucket: Bucket, over: object, relations: Mapping[str, RelationDescriptor] | None = None
) -> str | dict[str, Any]:
    from ..relation import Relation

    if isinstance(over, Relation):
        declared = _meta(over).split if _relation_bucket(over) is bucket else None
        if declared is None:
            raise LaceleafError("invalid_argument", "over= is a declaration: a name, or b.pages(), b.clips(), b.frames() "
                             "or b.chunks() of a name or a SELECT, or a SELECT string; filter with where=, as in "
                             "define('watch', tool, over=b.pages('pdfs'), where='page = 1')")
        return dict(declared)
    if isinstance(over, str):
        name = relation_name(over)
        return over if name is None else f"SELECT * FROM {_ref(name, relations)}"
    raise LaceleafError("invalid_argument", "over= is a name, a SELECT, or a Relation of this bucket")


def _group_by(group_by: str | Sequence[str] | None, tool: ToolTarget, batch: int | None) -> list[str] | None:
    from .plan import check_group_by_columns

    if group_by is None:
        return None
    if isinstance(group_by, str):
        cols: tuple[str, ...] = (group_by,)
    elif isinstance(group_by, Sequence) and not isinstance(group_by, (bytes, bytearray)):
        cols = tuple(group_by)
    else:
        raise LaceleafError("invalid_argument", "group_by= must be a column name or a non-empty sequence of column names")
    if not cols:
        raise LaceleafError("invalid_argument", "group_by columns must be distinct non-empty column names")
    check_group_by_columns(cols)
    if not takes_selection(tool):
        raise LaceleafError("invalid_argument", "group_by= divides the work of a selection tool; declare one with "
                         "@laceleaf.tool(input=\"selection\")")
    if batch is not None:
        raise LaceleafError("invalid_argument", "batch= packs units into one call; a selection tool already takes them all")
    return list(cols)


def _whole(value: object, label_: str) -> int | None:
    if value is not None and (type(value) is not int or value < 1):
        raise LaceleafError("invalid_argument", f"{label_} must be a positive whole number")
    return value  # type: ignore[return-value]


def binding_names(ctx: Ctx) -> Iterator[tuple[str, str, str]]:
    for ns in namespaces(ctx):
        for name in visible(ctx, ns):
            yield target(ns, name), ns, name


def check_binding_names(ctx: Ctx, extra: Sequence[str] = ()) -> None:
    """Refuse case-insensitive collisions among recipe public names, made collections, and existing relations."""
    taken = {n for n in _taken(ctx) if not n.startswith("_laceleaf")}
    taken.update(name.lower() for name in extra)
    for public_name, _, _ in binding_names(ctx):
        for view_name in (public_name, f"{public_name}_status", evidence_name(public_name)):
            key = view_name.lower()
            if key in taken:
                raise LaceleafError("name_collision", f"{view_name!r} would name two relations")
            taken.add(key)


def _taken(ctx: Ctx) -> set[str]:
    """Lower-cased names relations hold, with the evidence and status names derived from them."""
    out: set[str] = set()
    for n, d in ctx.relations.items():
        if "stage" not in d.meta:
            out.add(n.lower())
            if d.policy != "view" and d.cite_columns:
                out.add(evidence_name(n).lower())
            if d.policy == "derived":
                out.add(f"{n}_status".lower())
    return out


def _check_reads(ctx: Ctx, ns: str, name: str, rec: dict[str, Any]) -> list[str]:
    from ..sources import attach

    for u in rec["using"]:
        if u != name and resolve(ctx, ns, u) is None and resolve_name(ctx.rev, u, project=dotted(ns)) is None:
            raise LaceleafError("unknown_name", f"{u!r} is not a recipe {public(ns)!r} sees, nor a relation of this bucket")
    for u in reference_spec(rec)[0]:
        if u != name and resolve(ctx, ns, u) is None and resolve_name(ctx.rev, u, project=dotted(ns)) is None:
            if attach.split(ctx.bucket, u, ctx.rev) is not None:
                attach.require(ctx.bucket, u, ctx.rev)
            else:
                raise LaceleafError("unknown_name", f"{u!r} is not a recipe {public(ns)!r} sees, nor a relation of this bucket")
    return sql_reads(ctx, ns, rec)


def _validate_recipe_binding(
    ctx: Ctx,
    ns: str,
    name: str,
    rec: dict[str, Any],
    *,
    rid: str,
    ref_names: Sequence[str],
    parallel: int | None,
) -> bool:
    e = entry(ctx, ns)
    if ns == ROOT and name not in e["names"]:
        clash = {name.lower(), f"{name}_status".lower(), evidence_name(name).lower()} & _taken(ctx)
        if clash:
            raise LaceleafError(
                "name_collision",
                f"root recipe {name!r} would take the name {sorted(clash)[0]!r}, "
                "which a relation or its status or evidence view has. Nothing was changed.",
            )
    reads = _check_reads(ctx, ns, name, rec)
    cols = rec.get("group_by")
    if cols is not None:
        shape = [c for c, _ in bind(ctx, f"SELECT * FROM (\n{_rows_shape(rec['over'])}\n) s", ns)[2]]
        if missing := [c for c in cols if c not in shape]:
            raise LaceleafError("invalid_argument", f"group_by column(s) {', '.join(missing)} are not in the selection")
    stages = [(ns, u) for u in [*rec["using"], *ref_names] if resolve(ctx, ns, u) is not None]
    stages += [s for r in reads if (s := stage_of(ctx, r)) is not None]
    return (
        name in e["local"]
        and e["names"].get(name) == rid
        and (e.get("parallel") or {}).get(name) == parallel
        and all(d in entry(ctx, home)["names"] for home, d in stages)
    )


def _write_recipe_binding(
    bucket: Bucket,
    ns: str,
    name: str,
    rid: str,
    rec: dict[str, Any],
    parallel: int | None,
) -> None:
    with writing(bucket) as (ctx, _):
        e = _own(ctx, ns)
        ctx.recipes.setdefault(rid, rec)
        e["names"][name] = rid
        e["local"] = list(dict.fromkeys([*e["local"], name]))
        if parallel is not None:
            e.setdefault("parallel", {})[name] = parallel
        elif name in e.get("parallel", {}):
            del e["parallel"][name]
            if not e["parallel"]:
                del e["parallel"]
        check_binding_names(ctx)
        pin(ctx, [(ns, name)])
        made = layer(ctx, ns, name)
        if made in ctx.relations and not ctx.relations[made].meta.get("recipe_layer"):
            raise LaceleafError("name_collision", f"{made!r} already names a {public_kind(ctx.relations[made])}")
        _collect(ctx)


def define(bucket: Bucket, ns: str, name: str, tool: ToolTarget, *, over: object, where: str | None = None,
           using: str | Sequence[str] = (), reference: ReferenceSpec = (), batch: int | None = None,
           parallel: int | None = None, group_by: str | Sequence[str] | None = None) -> str:
    """Bind `name` in `ns` to this recipe (nothing runs), replacing what it was bound to; unchanged, nothing is
    written."""
    check_name(name, "recipe name")
    if "__" in name:
        raise LaceleafError("invalid_argument", f"recipe name {name!r} cannot contain '__'")
    configured = tool if isinstance(tool, ConfiguredTool) else None
    batch = _whole(batch, "batch") if batch is not None else _whole(configured and configured.batch, "batch")
    parallel = _whole(parallel, "parallel") if parallel is not None else _whole(configured and configured.parallel, "parallel")
    cols = _group_by(group_by, tool, batch)
    if where is not None and (not isinstance(where, str) or not where.strip()):
        raise LaceleafError("invalid_argument", "where= is a SQL condition string")
    ref_names, ref_keys = normalize_reference_spec(reference)
    if ref_keys and cols is not None:
        from .plan import check_keyed_reference_group_columns

        check_keyed_reference_group_columns(ref_keys, tuple(cols))
    tool_identity = recipe_tools.identity(tool, allow_selection=cols is not None)
    portable = recipe_tools.portable(tool)
    with reading(bucket) as ctx:
        declared = _declaration(bucket, over, ctx.relations)
        rec: dict[str, Any] = {"name": name, **tool_identity,
                               "over": declared, "where": where, "using": [using] if isinstance(using, str) else list(using)}
        if ref_names:   # a list, as digest() sorts dict keys and a run signs the references in order
            rec["reference"] = [[n, list(ref_keys[n]) if n in ref_keys else None] for n in ref_names]
        if batch is not None:
            rec["batch"] = batch
        if cols is not None:
            rec["group_by"] = cols
        rid = "r" + digest(rec)
        rec["portable"] = portable
        settled = _validate_recipe_binding(ctx, ns, name, rec, rid=rid, ref_names=ref_names, parallel=parallel)
    bucket._recipe_tools[rid] = tool
    if not settled:
        _write_recipe_binding(bucket, ns, name, rid, rec, parallel)
    return target(ns, name)


def inspect(bucket: Bucket, name: str) -> dict[str, Any]:
    """A root or project recipe as declared. Its ordered reference mapping can be passed to define()."""
    with reading(bucket) as ctx:
        ns, local = parse_target(ctx, name)
        rec = ctx.recipes[str(resolve(ctx, ns, local))]
        names, keys = reference_spec(rec)
        return {**copy.deepcopy({k: rec[k] for k in ("name", "tool", "over", "where", "using", "columns", "group_by",
                                                      "batch") if k in rec}),
                "reference": {n: keys.get(n) for n in names}, "parallel": parallel_for(ctx, ns, local)}


def _collect(ctx: Ctx) -> None:
    """Forget recipe records no project binds any more."""
    used = {rid for e in ctx.projects.values() for rid in e["names"].values()}
    for rid in [r for r in ctx.recipes if r not in used]:
        del ctx.recipes[rid]


def stale_layers(ctx: Ctx) -> list[str]:
    """Recipe layers no name stands for now and none shows: what replaced or dropped definitions left behind. None
    while some name does not bind, as its layer is then unknown."""
    bound = {made for names in ctx.published.values() for made in names.values()}
    for ns in namespaces(ctx):
        for name in visible(ctx, ns):
            try:
                bound.add(layer(ctx, ns, name))
            except LaceleafError:
                return []
    return [
        n for n, d in ctx.relations.items()
        if d.meta.get("recipe_layer")
        and not d.meta.get("status_for")
        and not d.meta.get("made_for")
        and not d.meta.get("scopes_for")
        and n not in bound
    ]


def drop_layers(ctx: Ctx, tx: Transaction, stale: Sequence[str]) -> None:
    """Drop the layers `stale` names (and their status/made/scopes companions), each after what reads it; one that
    something else reads stays."""
    stale_set = {n for n in stale if n in ctx.relations}
    if not stale_set:
        return
    companions = {
        owner: {
            r for r, d in ctx.relations.items()
            if d.meta.get("status_for") == owner
            or d.meta.get("made_for") == owner
            or d.meta.get("scopes_for") == owner
        }
        for owner in stale_set
    }
    keep_drop = set(stale_set)
    while True:
        drop_all = set(keep_drop)
        for owner in keep_drop:
            drop_all.update(companions[owner])
        blocked = {
            owner for owner in keep_drop
            if any(
                not (set(dependents(ctx.relations, member)) <= drop_all)
                for member in (owner, *companions[owner])
            )
        }
        if not blocked:
            break
        keep_drop -= blocked
    # Every dependent of what is left is itself left (checked above), so each drops after everything that reads it.
    left = {n: dependents(ctx.relations, n) for n in drop_all if n in ctx.relations}
    if not left:
        return
    for n in TopologicalSorter(left).static_order():
        tx.drop_relation(n)
    ctx.reload()
    ctx.touched = True


def drop(bucket: Bucket, name: str) -> bool:
    """Forget the recipe `name` (`"desk.names"` or `"names"`) and the layers no name stands for any more; False
    when `name` is no recipe."""
    with reading(bucket) as ctx:
        try:
            ns, local = parse_target(ctx, name)
        except LaceleafError:
            return False
        if local not in entry(ctx, ns)["names"]:
            raise LaceleafError("invalid_argument", f"{name!r} is inherited; drop it where it is defined")
        users = [target(home, m) for home, m in own(ctx) if (home, m) != (ns, local)
                 and (ns, local) in deps(ctx, home, entry(ctx, home)["names"][m])]
        if users:
            raise LaceleafError("invalid_argument", f"recipe {name} is used by {', '.join(users)}; drop those first")
    with writing(bucket) as (ctx, tx):
        e = _own(ctx, ns)
        del e["names"][local]
        e["local"] = [m for m in e["local"] if m != local]
        if local in e.get("parallel", {}):
            del e["parallel"][local]
            if not e["parallel"]:
                del e["parallel"]
        old_published = ctx.published.get(ns, {}).pop(local, None)
        old_scope = ctx.state["scopes"].get(ns, {}).pop(local, None)
        ctx.state["runs"].get(ns, {}).pop(local, None)
        _collect(ctx)
        save(ctx, tx)   # the dropped name's view goes before the layers it showed
        drop_layers(ctx, tx, stale_layers(ctx))
        shared_made = (
            old_scope.get("layer") if isinstance(old_scope, dict) and isinstance(old_scope.get("layer"), str) else None
        ) or (old_published if isinstance(old_published, str) else None)
        if (
            shared_made is not None
            and shared_made in ctx.relations
            and scopes.tombstone_scope_tx(
                ctx.bucket.core, tx, shared_made, scope_kind=scopes.KIND_STAGE, owner=f"{ns}:{local}"
            )
        ):
            ctx.reload()
            ctx.touched = True
    return True
