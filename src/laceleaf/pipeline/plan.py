"""Read-only selection, validation, and action planning for a tool run on the catalog.

A plan reads one pinned catalog revision (a `_RevisionHandle`) through its bound DuckDB connection and writes nothing to the
catalog. `select()` is the one selection helper `run()` and `plan()` share. A layer's prior state is read from
`<layer>_status` (columns `STATUS_COLUMNS`), which the runner publishes.
"""
from __future__ import annotations

import hashlib
import html
import math
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from contextlib import closing, nullcontext
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypedDict

import duckdb
import pyarrow as pa

from ..core.dep_cache import extract_sql_dependencies
from ..core.engine import (
    _transitive_identity,
    _validate_single_select,
    duckdb_ref,
    evidence_name,
    public_kind,
    refresh_order,
    resolve_name,
)
from ..core.pool import checkout_scoped_bound
from ..core.spec import (
    BindingsSpec,
    ColumnsSpec,
    ReferenceSpec,
    Tool,
    diff_code_parts,
    normalize_dep_names,
    normalize_reference_spec,
)
from ..errors import LaceleafError
from ..schema import (
    LAYER_FIXED,
    NAME,
    UnitState,
    arrow_to_duck,
    check_name,
    col_arrow_type,
    digest,
    has_cite,
    lit,
    normalize_bindings,
    q,
)
from ..sources import attach
from ..storage.handles import _meta, _relation_bucket, _RevisionHandle
from ..storage.refs import CLIP_UNIT, ENTITY_SQL, FILE_UNIT, PLUGIN_UNIT, REGION_UNIT, owner_ref_sql, parse_file_unit
from ..storage.sqldeps import normalized_sql_key, output_ordered, parse_sql
from ..storage.status_sql import (
    STATUS_VIEW_COLUMNS,
    keyed_ref_fingerprints_sql,
    stage_published_layer,
    whole_ref_fingerprint,
)
from ..units import plugins

if TYPE_CHECKING:
    from ..bucket import Bucket
    from ..storage.catalog import RelationDescriptor, Revision

type OverInput = str | duckdb.DuckDBPyRelation | pa.Table | Any


@dataclass(frozen=True, slots=True)
class RunOptions:
    """Keyword arguments shared by `Bucket.run()` and `Bucket.plan()` (validated by `build_spec`)."""

    over: OverInput
    into: str | None = None
    columns: ColumnsSpec | None = None
    bindings: BindingsSpec | None = None
    settings: Mapping[str, Any] | None = None
    using: str | Sequence[str] = ()
    reference: ReferenceSpec = ()
    batch: int | None = None
    selection: bool = False   # the tool takes a Selection: one call, or one per group of `group_by`
    parallel: int = 1
    rate_limit: float | None = None
    split_on_error: bool | None = None
    group_by: tuple[str, ...] = ()
    reuse: bool = True
    strict: bool = False
    # (owner, selection) of the units this run brings up to date in a shared layer; found for ordinary runs over
    # a saved view when None
    scope: tuple[str, Any] | None = None
    # the layer a recipe stage's previous declaration made: units it holds that run here are reruns
    previous: str | None = None
    # the name a `using=` or `reference=` layer is signed by, when not its own
    signed_names: Mapping[str, str] | None = None
    # the recipe a stage runs for, named in place of its layer in refusals
    recipe: str | None = None
    # the project whose names `over=` and the inputs resolve in
    project: str | None = None


class PlanCounts(TypedDict):
    run: int
    rerun: dict[str, int]   # of `run`: units whose results are replaced, by why (`tool changed`, ...)
    reuse: int
    wait: int
    newly_waiting: int
    touched_prior: bool
    notices: list[str]
    rerun_by_ref: dict[str, str]
    run_items: list[tuple[str, str, str]]   # `(unit_ref, using_sig, source_sig)` for `action = 'run'` when requested


def rerun_text(rerun: Mapping[str, int]) -> list[str]:
    """`3 rerun (tool changed)`, one per reason."""
    return [f"{n} rerun ({why})" for why, n in sorted(rerun.items())]


def notice_lines(notices: Sequence[str]) -> str:
    """One `notice: ...` line per notice, each after a newline, as the CLI prints them."""
    return "".join(f"\nnotice: {n}" for n in notices)


@dataclass
class Plan:
    layer: str | None
    to_run: int = 0
    rerun: dict[str, int] = field(default_factory=dict)
    reused: int = 0
    waiting: int = 0
    notices: list[str] = field(default_factory=list)
    grain: str = ""
    reused_from_preview: int = 0
    to_remove: int = 0
    paid: bool = False
    batch: int | None = None
    # the units a scoped plan would run, so plans of stages sharing a layer count shared work once
    rerun_by_ref: dict[str, str] = field(default_factory=dict, repr=False, compare=False)
    run_refs: frozenset[str] = field(default=frozenset(), repr=False, compare=False)

    @property
    def paid_calls(self) -> int:
        if not self.paid or self.to_run <= 0:
            return 0
        if self.batch is not None and self.batch > 1:
            return math.ceil(self.to_run / self.batch)
        return self.to_run

    def to_dict(self) -> dict[str, Any]:
        """Plain JSON-serializable dict describing the run plan."""
        return {
            "layer": self.layer,
            "grain": self.grain,
            "to_run": self.to_run,
            "rerun": dict(self.rerun),
            "reused": self.reused,
            "waiting": self.waiting,
            "to_remove": self.to_remove,
            "reused_from_preview": self.reused_from_preview,
            "paid": self.paid,
            "paid_calls": self.paid_calls,
            "batch": self.batch,
            "notices": list(self.notices),
        }

    def __str__(self) -> str:
        return self._head() + notice_lines(self.notices)

    def _head(self) -> str:
        target = f" -> {self.layer}" if self.layer is not None else " (preview)"
        head = f"{self.grain}{target}" if self.grain else (self.layer or "(preview)")
        sess = f" ({self.reused_from_preview} from preview)" if self.reused_from_preview else ""
        parts: list[str] = []
        if self.to_run or not (self.reused or self.waiting or self.to_remove):
            paid = f" ({self.paid_calls} paid {'call' if self.paid_calls == 1 else 'calls'})" if self.paid_calls else ""
            parts.append(f"{self.to_run} to run{paid}")
        parts += rerun_text(self.rerun)
        if self.reused:
            parts.append(f"{self.reused} reused{sess}")
        if self.waiting:
            parts.append(f"{self.waiting} waiting")
        if self.to_remove:
            parts.append(f"{self.to_remove} to remove")
        return f"{head}: {', '.join(parts)}"

    def _repr_html_(self) -> str:
        notices_html = ""
        if self.notices:
            items = "".join(f"<li>{html.escape(n)}</li>" for n in self.notices)
            notices_html = f"<ul>{items}</ul>"
        return f"<div class='laceleaf-plan'><strong>{html.escape(self._head())}</strong>{notices_html}</div>"


# ---- the pinned revision and the shared selection -------------------------------------------------------------

def _checkout_scoped(
    bucket: Bucket,
    rev: Revision,
    *,
    targets: Iterable[str] | None = None,
    project: str | None = None,
) -> tuple[
    duckdb.DuckDBPyConnection,
    Callable[[duckdb.DuckDBPyConnection], None] | None,
    Callable[[Iterable[str]], None] | None,
]:
    """Checkout a bound connection synced only to `targets` (full catalog when `targets is None`)."""
    return checkout_scoped_bound(bucket.core, rev, targets=targets, project=project)


def _pin_with_targets(
    bucket: Bucket,
    *,
    rev: Revision | None = None,
    targets: Iterable[str] | Callable[[Revision], Iterable[str] | None] | None = None,
    project: str | None = None,
) -> tuple[_RevisionHandle, Callable[[Iterable[str]], None] | None]:
    if bucket._closed:
        raise LaceleafError("closed", "bucket is closed")
    if rev is not None:
        resolved = targets(rev) if callable(targets) else targets
        con, release, ensure = _checkout_scoped(bucket, rev, targets=resolved, project=project)
        return _RevisionHandle(rev, nullcontext(rev), con, release=release), ensure
    ctx = bucket.core._read_rev()
    rev = ctx.__enter__()
    try:
        resolved = targets(rev) if callable(targets) else targets
        con, release, ensure = _checkout_scoped(bucket, rev, targets=resolved, project=project)
    except BaseException:
        ctx.__exit__(None, None, None)
        raise
    return _RevisionHandle(rev, ctx, con, release=release), ensure


def pin(
    bucket: Bucket,
    *,
    rev: Revision | None = None,
    targets: Iterable[str] | None = None,
    project: str | None = None,
) -> _RevisionHandle:
    """Hold the bucket's current revision (or a specific held `rev`) for one plan, run, or row lookup."""
    handle, _ = _pin_with_targets(bucket, rev=rev, targets=targets, project=project)
    return handle


@dataclass
class Selection:
    """What `over=` selects, bound at one revision: `sql` yields `unit_ref` and the selection's other columns on
    `con`. A held Relation stays at its own revision: its rows are read through its own pinned connection into a
    scratch table there, so its SQL is never run against a later revision."""

    sql: str
    con: duckdb.DuckDBPyConnection
    handle: _RevisionHandle          # keeps `rev` pinned and `con` open; hold it while reading `sql`
    deps: tuple[str, ...] = ()       # catalog relations the selection reads, by name at `rev`
    name: str | None = None          # the relation `over=` named whole
    scope: tuple[str, str | None] | None = None   # (owner, live SQL or None) of a durable selection
    ordered: bool = False            # `over=` fixes the order of its rows
    keys: tuple[tuple[str, str], ...] = ()   # the source's key columns and DuckDB types, in key order
    descriptor: RelationDescriptor | None = None   # the whole relation `over=` named, at the pinned revision
    scratch: str | None = None
    bound_sql: str | None = None   # durable catalog-bound SQL for `over=`, when available (None for Arrow)

    @property
    def rev(self) -> Revision:
        return self.handle.rev

    @property
    def revision(self) -> int:
        return self.handle.revision

    def close(self) -> None:
        if self.scratch is not None:
            self.con.execute(f"DROP TABLE IF EXISTS {self.scratch}")
            self.scratch = None


def relation_name(over: object) -> str | None:
    """`over` as the name of a relation, a project-qualified one included; None for anything else."""
    if isinstance(over, str) and all(NAME.match(part) for part in over.strip().split(".")):
        return over.strip()
    return None


def kind_of(relations: Mapping[str, RelationDescriptor], name: str | None) -> str | None:
    desc = relations.get(name) if name is not None else None
    if desc is not None and desc.policy == "derived" and desc.meta.get("recipe_layer"):
        return "layer"   # a recipe stage's layer is internal (hidden from names()) but plans like any layer
    return public_kind(desc) if desc is not None else None


def _arrow(over: Any) -> pa.Table:
    if isinstance(over, pa.Table):
        return over
    if hasattr(over, "__arrow_c_stream__"):
        try:
            return pa.table(over)
        except Exception as e:
            raise LaceleafError("invalid_argument", f"could not read Arrow stream for over=: {e}") from e
    if hasattr(over, "to_arrow") and callable(over.to_arrow):
        try:
            table = over.to_arrow()
        except Exception as e:
            raise LaceleafError("invalid_argument", f"could not convert over= via to_arrow(): {e}") from e
        if isinstance(table, pa.Table):
            return table
        raise LaceleafError("invalid_argument", "over=.to_arrow() must return a pyarrow.Table")
    raise LaceleafError(
        "invalid_argument",
        "over= must be a name, a SELECT, a DuckDB relation, a pyarrow.Table, or an Arrow-compatible DataFrame",
    )


def _bind_sql(bucket: Bucket, rev: Revision, sql: str, project: str | None) -> tuple[str, tuple[str, ...]]:
    try:
        _, bound, deps, *_ = extract_sql_dependencies(bucket.core, rev, sql, project=project)
    except LaceleafError as e:
        raise LaceleafError("invalid_sql", f"over= is not a query laceleaf can run: {e}") from None
    return bound, deps


def _bind_named_relation(
    sel: Selection,
    rels: Mapping[str, RelationDescriptor],
    found: str,
) -> str:
    sel.name, sel.deps, sel.sql = found, (found,), f"SELECT * FROM {duckdb_ref(found, rels.get(found))}"
    sel.bound_sql = sel.sql
    sel.descriptor = rels[found]
    return sel.sql


def _materialize_selection_table(sel: Selection, table: pa.Table) -> None:
    sel.scratch = f"_laceleaf.selsrc_{id(sel)}"
    sel.con.register("_laceleaf_over", table)
    try:
        sel.con.execute(f"CREATE OR REPLACE TABLE {sel.scratch} AS SELECT * FROM _laceleaf_over")
    finally:
        sel.con.unregister("_laceleaf_over")
    sel.sql = f"SELECT * FROM {sel.scratch}"


def _bind_duckdb_relation(
    bucket: Bucket,
    over: duckdb.DuckDBPyRelation,
    sel: Selection,
    at: _RevisionHandle,
    project: str | None,
) -> tuple[str | None, pa.Table | None]:
    owner = _relation_bucket(over)   # type: ignore[arg-type]
    if owner is not None and owner is not bucket and Path(owner.core.root).resolve() != Path(bucket.core.root).resolve():
        raise LaceleafError("invalid_argument", "over= is a Relation from another bucket; its unit refs mean different records here")
    meta = _meta(over)   # type: ignore[arg-type]
    held = meta.rev_handle
    rels = at.rev.relations
    coll = meta.collection
    if (
        coll is not None
        and not meta.evidence
        and meta.split is None
        and (held is None or held.revision == at.revision)
        and (found := resolve_name(at.rev, coll, project=project)) is not None
        and kind_of(rels, found) is not None
    ):
        return _bind_named_relation(sel, rels, found), None
    if held is not None and held.con is not None:
        sel.handle, sel.con = held, held.cursor(project)
    text: str | None
    try:
        text = over.sql_query()
        sel.ordered = _orders_itself(sel.con, text)
        sel.bound_sql, sel.deps = _bind_sql(bucket, sel.rev, text, project)
    except (duckdb.Error, LaceleafError):
        text = None
    try:
        table = over.to_arrow_table()
    except duckdb.Error as e:
        raise LaceleafError("invalid_sql", f"over= could not be read: {e}") from e
    return text, table


def select(bucket: Bucket, over: OverInput, *, at: _RevisionHandle, project: str | None = None,
           scope: tuple[str, Any] | None = None, durable: bool = False) -> Selection:
    """Bind `over=` at the pinned revision `at`: a relation name, a SELECT, a bucket Relation (read at its own
    revision), or an Arrow table/frame. `scope` is the (owner, selection) a caller passes; with `durable` and no
    scope, a selection that reads a saved view owns `sql:<key>` of its SQL."""
    sel = Selection(sql="", con=at.cursor(project), handle=at)
    text: str | None = None   # the SQL a durable scope keys on
    if (name := relation_name(over)) is not None:
        rels = at.rev.relations
        found = resolve_name(at.rev, name, project=project)
        if found is None or kind_of(rels, found) is None:
            raise LaceleafError("unknown_name", f"there is no relation named {name!r} in this bucket")
        text = _bind_named_relation(sel, rels, found)
    elif isinstance(over, str):
        clean = _validate_select(sel.con, over)
        sel.sql, sel.deps = _bind_sql(bucket, at.rev, clean, project)
        sel.bound_sql = sel.sql
        sel.ordered = _orders_itself(sel.con, clean)
        text = clean
    else:
        if isinstance(over, duckdb.DuckDBPyRelation):
            text, table = _bind_duckdb_relation(bucket, over, sel, at, project)
        else:
            table, sel.ordered = _arrow(over), True
        if table is not None:
            _materialize_selection_table(sel, table)
    rels = sel.rev.relations
    sel.keys = _source_keys(rels, sel)
    if scope is not None:
        owner, live = scope
        sel.scope = (owner, live if isinstance(live, str) else (sel.bound_sql or text))
    elif durable and text is not None and any(kind_of(rels, d) == "view" for d in sel.deps):
        sel.scope = (f"sql:{normalized_sql_key(text)}", text)
    return sel


def _relation_keys(rels: Mapping[str, RelationDescriptor], name: str,
                   cols: Sequence[str] = ()) -> tuple[tuple[str, str], ...]:
    desc = rels[name]
    if public_kind(desc) == "collection" or name.startswith("_files__"):
        return tuple((c, t) for c, t in FILE_UNIT_KEYS[_columns_unit_kind(cols)])
    if desc.policy == "derived":
        return tuple((str(c), str(t)) for c, t in layer_source_keys(desc))
    if desc.policy == "view":
        return ()
    types = dict(desc.schema)
    return tuple((k, types.get(k, "VARCHAR")) for k in desc.keys)


def _source_keys(rels: Mapping[str, RelationDescriptor], sel: Selection) -> tuple[tuple[str, str], ...]:
    """The key columns a selection carries from the one keyed relation it reads (none when it reads several)."""
    try:
        cols = [str(r[0]) for r in sel.con.execute(f"DESCRIBE {sel.sql}").fetchall()]
    except duckdb.Error:
        return ()
    if sel.name is not None:
        return _relation_keys(rels, sel.name, cols)
    roots = {r for d in sel.deps if d in rels for r in refresh_order(rels, d)
             if rels[r].policy != "view" and not r.startswith("_probe")}
    if len(roots) != 1:
        return ()
    keys = _relation_keys(rels, roots.pop(), cols)
    return keys if keys and all(k in cols for k, _ in keys) else ()


def _validate_select(con: duckdb.DuckDBPyConnection, sql: str) -> str:
    try:
        return _validate_single_select(con, sql)
    except LaceleafError as e:
        code = "read_only" if "single SELECT" in str(e) else "invalid_sql"
        raise LaceleafError(code, f"over= must be one SELECT: {e}") from None


# ---- the run spec ---------------------------------------------------------------------------------------------

@dataclass
class RunSpec:
    bucket: Bucket
    tool: Tool
    over: OverInput
    into: str | None
    using: list[str]
    reference_names: list[str]
    options: RunOptions
    selection: bool
    pin: _RevisionHandle | None = None   # the revision the plan reads layer state at: the current one
    source: Selection | None = None
    project: str | None = None
    reference_keys: dict[str, tuple[str, str]] = field(default_factory=dict)
    reuse: bool = True
    group_by: tuple[str, ...] = ()
    group_keys_types: list[list[str]] = field(default_factory=list)
    group_map_table: str | None = None
    group_member_count: int = 0
    group_current_sql: str | None = None
    homes: list[str] = field(default_factory=list)
    sel_sql: str = ""
    sel_table: str | None = None
    has_plugin_parts: bool = False
    part_payloads: dict[tuple[str, str], dict[str, dict[str, Any]]] = field(default_factory=dict)
    sel_has_tilde: bool | None = None
    sel_has_caret: bool | None = None
    proj_src_table: str | None = None
    ref_key_tables: list[str] = field(default_factory=list)
    frozen_statuses: set[str] = field(default_factory=set)
    columns: list[list[str]] = field(default_factory=list)
    source_keys: list[list[str]] = field(default_factory=list)
    source_discriminator: bool = False
    held: list[list[Any]] = field(default_factory=list)
    recipe_sig: str = ""
    run_sig: str = ""
    scope: tuple[str, str | None] | None = None
    previous: str | None = None
    signed_names: Mapping[str, str] = field(default_factory=dict)
    recipe: str | None = None
    _ensure_bound_fn: Callable[[Iterable[str]], None] | None = field(default=None, repr=False, compare=False)

    def ensure_bound(self, targets: Iterable[str]) -> None:
        if self._ensure_bound_fn is not None:
            self._ensure_bound_fn(targets)

    @property
    def con(self) -> duckdb.DuckDBPyConnection:
        assert self.pin is not None
        return self.pin.cursor(self.project)

    @property
    def relations(self) -> Mapping[str, RelationDescriptor]:
        assert self.pin is not None
        return self.pin.rev.relations

    def kind(self, name: str | None) -> str | None:
        return kind_of(self.relations, name)

    def layer(self, name: str | None) -> RelationDescriptor | None:
        desc = self.relations.get(name) if name is not None else None
        return desc if desc is not None and desc.policy == "derived" else None

    def one(self, sql: str) -> tuple[Any, ...] | None:
        return self.con.execute(sql).fetchone()

    def named_inputs(self) -> dict[str, str]:
        """Physical references whose public names match unbound keyword parameters."""
        return {layer: public for layer in self.reference_names
                if (public := self.signed_names.get(layer, layer)) in self.tool.keyword_inputs}

    def keyed_ref_list(self) -> list[tuple[str, str, str]]:
        """Ordered `(ref_name, left_col, right_col)` triples for keyed references."""
        return [(n, *self.reference_keys[n]) for n in self.reference_names if n in self.reference_keys]


def check_group_by_columns(group_by: Sequence[str]) -> None:
    """Validate `group_by` / `per()` column names consistently for `run()`, `plan()`, `per()`, and `define()`."""
    if any(not isinstance(c, str) or not c.strip() for c in group_by) or len(set(group_by)) != len(group_by):
        raise LaceleafError("invalid_argument", "group_by columns must be distinct non-empty column names")
    if any(c.lower() == "unit_ref" for c in group_by):
        raise LaceleafError(
            "invalid_argument",
            "group_by cannot include 'unit_ref'; group by a data column or use a per-unit tool",
        )


def check_keyed_reference_group_columns(ref_keys: Mapping[str, tuple[str, str]], group_by: Sequence[str]) -> None:
    """Validate that every keyed reference left column is in `group_by`."""
    bad_cols = [left for left, _ in ref_keys.values() if left not in group_by]
    if bad_cols:
        raise LaceleafError(
            "invalid_argument",
            f"keyed reference column(s) {', '.join(bad_cols)} must be among group_by columns {list(group_by)}",
        )


def _sql_targets(bucket: Bucket, rev: Revision, sql: str, project: str | None) -> list[str] | None:
    try:
        _, _, deps, *_, uses_citations = extract_sql_dependencies(bucket.core, rev, sql, project=project)
    except LaceleafError:
        return None
    return [*deps, *(["citations"] if uses_citations or "cite_page" in sql.lower() else ())]


def _over_targets(bucket: Bucket, rev: Revision, over: OverInput, project: str | None) -> list[str] | None:
    """Catalog targets referenced by `over=` (None when `over=` is invalid SQL that `select()` will reject)."""
    direct_name: str | None = relation_name(over)
    if direct_name is None and isinstance(over, duckdb.DuckDBPyRelation):
        meta = _meta(over)  # type: ignore[arg-type]
        held, coll = meta.rev_handle, meta.collection
        if coll is not None and not meta.evidence and meta.split is None and (held is None or held.revision == rev.revision):
            direct_name = coll
        elif meta.split is not None and isinstance(meta.split.get("source"), str):
            direct_name = str(meta.split["source"])
        else:
            try:
                return _sql_targets(bucket, rev, over.sql_query(), project) or []
            except duckdb.Error:
                return []
    if direct_name is not None:
        resolved = resolve_name(rev, direct_name, project=project) or direct_name
        return [resolved] if resolved in rev.relations else []
    if isinstance(over, str):
        return _sql_targets(bucket, rev, over, project)
    return []


def _layer_matches_tool_columns(
    entry: RelationDescriptor,
    want_cols: Sequence[tuple[str, str, str]],
) -> bool:
    have_map = {n.lower(): str(t).upper() for n, t in layer_columns(entry)}
    cite_lower = {c.lower() for c in entry.cite_columns}
    for col_low, raw_t, duck_t in want_cols:
        if col_low not in have_map:
            return False
        if raw_t == "cite":
            if col_low not in cite_lower and have_map[col_low] not in ("VARCHAR", "VARCHAR[]"):
                return False
        elif have_map[col_low] != duck_t:
            return False
    return True


def _compatible_reuse_layers(
    rels: Mapping[str, RelationDescriptor],
    tool: Tool,
    options: RunOptions,
) -> list[str]:
    want_cols = [(n.lower(), t, arrow_to_duck(col_arrow_type(t)).upper()) for n, t in tool.columns]
    return [
        rname
        for rname, entry in sorted(rels.items())
        if entry.policy == "derived"
        and not entry.meta.get("unfilled")
        and not entry.meta.get("status_for")
        and is_selection_layer(entry) == options.selection
        and (not options.selection or entry.meta.get("group_by") == list(options.group_by))
        and _layer_matches_tool_columns(entry, want_cols)
    ]


def _append_rel_target(
    targets: list[str],
    rev: Revision,
    name: str | None,
    project: str | None,
    *,
    with_status: bool = False,
) -> None:
    if not name:
        return
    resolved = resolve_name(rev, name, project=project) or name
    if resolved in rev.relations:
        targets.append(resolved)
    if with_status:
        targets.extend(
            extra
            for extra in (f"{resolved}_status", f"_status__{resolved}", f"_scopes__{resolved}")
            if extra in rev.relations
        )


def _targets_for_build_spec(
    bucket: Bucket,
    rev: Revision,
    tool: Tool,
    options: RunOptions,
    into: str | None,
    using: Sequence[str],
    ref_names: Sequence[str],
) -> list[str]:
    """Minimal catalog targets a `RunSpec` needs bound on its pinned connection (skips sibling projects and citations unless used)."""
    over_tgts = _over_targets(bucket, rev, options.over, options.project)
    if over_tgts is None:
        return []
    rels, project = rev.relations, options.project
    targets: list[str] = list(over_tgts)
    for u in using:
        _append_rel_target(targets, rev, u, project, with_status=True)
    for r in ref_names:
        resolved = resolve_name(rev, r, project=project) or r
        if resolved in rels:
            targets.append(resolved)
            if (published := stage_published_layer(rels, resolved)) is not None and published in rels:
                targets.append(published)
    status_layers = [into] if into is not None else (_compatible_reuse_layers(rels, tool, options) if options.reuse else [])
    for layer in (*status_layers, options.previous):
        _append_rel_target(targets, rev, layer, project, with_status=True)
    return targets


def build_spec(
    bucket: Bucket,
    fn: Callable[..., Any],
    options: RunOptions,
    *,
    rev: Revision | None = None,
) -> RunSpec:
    """Validate run arguments, pin the current revision (or supplied `rev`) and bind `over=` at it (writes nothing)."""
    if options.selection and options.batch is not None:
        raise LaceleafError("invalid_argument", "batch= packs units into one call; a selection tool already takes them all")
    rate = options.rate_limit
    if rate is not None and (type(rate) not in (int, float) or not math.isfinite(rate) or rate <= 0):
        raise LaceleafError("invalid_argument", "rate_limit must be a positive finite number of calls per second")
    if options.split_on_error is not None and type(options.split_on_error) is not bool:
        raise LaceleafError("invalid_argument", "split_on_error must be boolean")
    if type(options.parallel) is not int or options.parallel < 1:
        raise LaceleafError("invalid_argument", "parallel must be a whole number of at least 1")
    group_by = tuple(options.group_by)
    if group_by and not options.selection:
        raise LaceleafError(
            "invalid_argument",
            "group_by= divides the work of a selection tool; declare one with @laceleaf.tool(input=\"selection\")",
        )
    check_group_by_columns(group_by)
    if type(options.reuse) is not bool:
        raise LaceleafError("invalid_argument", "reuse must be boolean")
    if type(options.strict) is not bool:
        raise LaceleafError("invalid_argument", "strict must be boolean")
    tool = Tool(fn, options.columns, options.settings, options.bindings)
    into = check_name(options.into, "layer name") if options.into is not None else None
    using = list(normalize_dep_names(options.using))
    ref_names, ref_keys = normalize_reference_spec(options.reference)
    if ref_keys and options.selection:
        check_keyed_reference_group_columns(ref_keys, group_by)
    if options.batch is not None and (type(options.batch) is not int or options.batch < 1):
        raise LaceleafError("invalid_argument", "batch must be a positive whole number")
    at, ensure_bound = _pin_with_targets(
        bucket,
        rev=rev,
        targets=lambda r: _targets_for_build_spec(bucket, r, tool, options, into, using, ref_names),
        project=options.project,
    )
    try:
        source = select(bucket, options.over, at=at, project=options.project,
                        scope=None if options.selection else options.scope,
                        durable=into is not None and not options.selection)
    except BaseException:
        at.close()
        raise
    return RunSpec(
        bucket=bucket, tool=tool, over=options.over, into=into, using=using, reference_names=list(ref_names),
        options=options, selection=options.selection, pin=at, source=source,
        project=options.project, reference_keys=ref_keys, reuse=options.reuse,
        group_by=group_by, scope=source.scope, previous=options.previous,
        signed_names=dict(options.signed_names or {}), recipe=options.recipe,
        _ensure_bound_fn=ensure_bound,
    )


# ---- selecting units ------------------------------------------------------------------------------------------

def _ref_column(spec: RunSpec) -> tuple[list[str], int, bool, dict[str, str]]:
    assert spec.source is not None
    try:
        described = spec.source.con.execute(f"DESCRIBE ({spec.source.sql})").fetchall()
    except duckdb.Error as e:
        raise LaceleafError("invalid_sql", f"over= could not be read: {e}") from e
    names, types = [str(r[0]) for r in described], [str(r[1]) for r in described]
    hits = [i for i, n in enumerate(names) if n.lower() == "unit_ref"]
    if not hits:
        raise LaceleafError("no_unit_ref", "the selection has no unit_ref column")
    if len(hits) > 1:
        raise LaceleafError("ambiguous_unit_ref", "the selection has more than one unit_ref column; keep one")
    return names, hits[0], types[hits[0]] == "VARCHAR", dict(zip(names, types, strict=True))


def _source_rows(spec: RunSpec, cols: str) -> str:
    """`cols` of the selection's rows as a table on the plan's connection. A held Relation's rows come over from
    its own revision's connection as Arrow."""
    assert spec.source is not None
    src, table = spec.source, f"_laceleaf.selin_{id(spec)}"
    try:
        if src.handle is spec.pin:
            spec.con.execute(f"CREATE OR REPLACE TABLE {table} AS SELECT {cols} FROM ({src.sql})")
        else:
            spec.con.register("_laceleaf_over", src.con.sql(f"SELECT {cols} FROM ({src.sql})").to_arrow_table())
            try:
                spec.con.execute(f"CREATE OR REPLACE TABLE {table} AS SELECT * FROM _laceleaf_over")
            finally:
                spec.con.unregister("_laceleaf_over")
    except duckdb.Error as e:
        raise LaceleafError("invalid_sql", f"over= could not be read: {e}") from e
    return table


def _home_of(rels: Mapping[str, RelationDescriptor], prefix: str) -> str | None:
    """The public relation whose units carry `prefix` before their ':' (a file collection's are its storage's)."""
    if kind_of(rels, prefix) in ("table", "layer", "collection"):
        return prefix
    public = prefix.removeprefix("_files__")
    return public if public != prefix and kind_of(rels, public) == "collection" else None


def unit_prefix(rels: Mapping[str, RelationDescriptor], home: str) -> str:
    return f"_files__{home}" if kind_of(rels, home) == "collection" and f"_files__{home}" in rels else home


def _base(ref: str) -> str:
    """The unit a page, clip, chunk, or region was cut from, by its current unit_ref."""
    return f"coalesce(file_ref(coalesce(chunk_parent({ref}), region_parent({ref}), {ref})), chunk_parent({ref}), region_parent({ref}), {ref})"


def _sign_plugin_parts(spec: RunSpec) -> None:
    """Add per-part content hashes to the selected rows without changing their stable citation refs."""
    from .unit_build import plugin_payload_for_ref

    assert spec.source is not None and spec.sel_table is not None
    names, _, _, _ = _ref_column(spec)
    # parts() carries canonical JSON, including nested attributes that have no projected SQL column.
    payload_hash = "md5(data_json::VARCHAR)" if "data_json" in names else "NULL::VARCHAR"
    rows = spec.source.con.execute(
        f"SELECT unit_ref, first({payload_hash}) FROM ({spec.source.sql}) "
        "WHERE contains(unit_ref, '@') GROUP BY unit_ref"
    ).fetchall()
    signatures = []
    for ref, signature in rows:
        if signature is None:
            parsed = parse_file_unit(ref.partition(":")[0], ref)
            if parsed is None or parsed.plugin_kind is None:
                continue
            payload = plugin_payload_for_ref(spec, ref, parsed)
            signature = hashlib.md5(plugins.canonical_json(payload, "unit data").encode()).hexdigest()
        signatures.append({"ref": ref, "sig": signature})
    con = spec.con
    con.execute(f"ALTER TABLE {spec.sel_table} ADD COLUMN _laceleaf_part_sig VARCHAR")
    if signatures:
        with closing(con.cursor()) as cur:
            cur.register("_part_signatures", pa.Table.from_pylist(signatures))
            cur.execute(f"UPDATE {spec.sel_table} s SET _laceleaf_part_sig = p.sig "
                        "FROM _part_signatures p WHERE s.unit_ref = p.ref")


def _verify_current_refs(spec: RunSpec, is_text: bool) -> None:
    """Populate `spec.homes` and refuse any selected `unit_ref` that is not current."""
    assert spec.sel_table is not None
    found = spec.con.execute(
        f"SELECT split_part(unit_ref, ':', 1), count(*), "
        f"bool_or(contains(unit_ref, '~')), "
        f"bool_or(contains(unit_ref, '^')), bool_or(contains(unit_ref, '@')), "
        f"bool_or(contains(unit_ref, '~') OR contains(unit_ref, '^') OR contains(unit_ref, '#') OR starts_with(unit_ref, 'unit:') "
        f"OR contains(split_part(unit_ref, ':', 2), 'p') OR contains(split_part(unit_ref, ':', 2), 'u')) "
        f"FROM {spec.sel_table} GROUP BY 1"
    ).fetchall()
    spec.homes = sorted({h for n, _, _, _, _, _ in found if (h := _home_of(spec.relations, str(n))) is not None})
    if spec.homes:
        extra = list(spec.homes)
        for h in spec.homes:
            desc = spec.relations.get(h)
            pub = desc.meta.get("public_name") if desc is not None else None
            if isinstance(pub, str) and pub in spec.relations:
                extra.append(pub)
            elif h.startswith("_files__") and h[8:] in spec.relations:
                extra.append(h[8:])
        spec.ensure_bound(extra)
    spec.sel_has_tilde = any(bool(t) for _, _, t, _, _, _ in found)
    spec.sel_has_caret = any(bool(c) for _, _, _, c, _, _ in found)
    spec.has_plugin_parts = any(bool(parts) for _, _, _, _, parts, _ in found)
    if spec.has_plugin_parts:
        _sign_plugin_parts(spec)
    needs_base = any(bool(b) for _, _, _, _, _, b in found)
    total = stale = sum(int(n) for _, n, _, _, _, _ in found)
    if spec.homes and is_text:   # a unit_ref is text; a column of anything else names no unit
        current = " UNION ALL ".join(f"SELECT unit_ref FROM {duckdb_ref(h, spec.relations.get(h))}" for h in spec.homes)
        ref_expr = _base("s.unit_ref") if needs_base else "s.unit_ref"
        row = spec.one(f"SELECT count(*) FROM {spec.sel_table} s WHERE s.unit_ref NOT LIKE '%@%' "
                       f"AND {ref_expr} NOT IN ({current})")
        stale = int(row[0]) if row else 0
    if stale:
        raise LaceleafError(
            "gone",
            f"{stale} of the {total} selected unit_ref(s) are not current: "
            f"their rows changed or were removed. Select again from what is current.",
        )


def _orders_itself(con: duckdb.DuckDBPyConnection | None, over: OverInput) -> bool:
    """Whether `over` fixes the order of its rows: an Arrow table or frame, or a query whose output has an ORDER BY."""
    if isinstance(over, duckdb.DuckDBPyRelation):
        over = over.sql_query()
    if not isinstance(over, str):
        return True
    try:
        if con is None:
            return output_ordered(parse_sql(over))
        with closing(con.cursor()) as cur:
            return output_ordered(parse_sql(over, cur))
    except duckdb.Error:
        return False


def source_order(ref: str) -> str:
    """The canonical order of a whole named source's units: by the number in their unit_ref, then the unit_ref."""
    return f"TRY_CAST(split_part(split_part({ref}, ':', 2), '.', 1) AS BIGINT) NULLS LAST, {ref}"


def group_ref_expr(group_cols: Sequence[str], *, order: str) -> str:
    """Aggregate SQL for a selection call's unit_ref, `_group:g<key12>.<members12>`: its entity is its key, its
    version its members in `order`."""
    fields = ", ".join(f"{q(c)} := {q(c)}" for c in group_cols)
    key_hash = f"substr(md5(to_json(struct_pack({fields}))), 1, 12)" if group_cols else "substr(md5('{}'), 1, 12)"
    member_hash = f"substr(md5(coalesce(string_agg(unit_ref::VARCHAR, ',' ORDER BY {order}), '')), 1, 12)"
    return f"'_group:g' || {key_hash} || '.' || {member_hash}"


def dedup_group_members_sql(source_expr: str, group_by: Sequence[str], *, canonical: bool) -> str:
    """Deduplicate `source_expr` to one row per `unit_ref` with its selection order `_laceleaf_ord` and `group_by` keys."""
    first_keys = "".join(f", any_value({q(c)}) AS {q(c)}" for c in group_by)
    order = f"ORDER BY {source_order('unit_ref::VARCHAR')}" if canonical else ""
    return (
        f"SELECT unit_ref::VARCHAR AS unit_ref, min(_laceleaf_ord) AS _laceleaf_ord{first_keys} "
        f"FROM (SELECT *, row_number() OVER ({order}) AS _laceleaf_ord FROM {source_expr}) "
        f"GROUP BY unit_ref::VARCHAR"
    )


def group_calls_sql(raw_expr: str, group_by: Sequence[str], *, extra_select: str = "") -> str:
    """Aggregate deduplicated member rows `raw_expr` into one call `unit_ref` per group of `group_by`."""
    group = f" GROUP BY {', '.join(q(c) for c in group_by)}" if group_by else ""
    return f"SELECT {group_ref_expr(group_by, order='_laceleaf_ord')} AS unit_ref{extra_select} FROM {raw_expr}{group}"


def current_group_refs_sql(member_sql: str, group_by: Sequence[str], *, canonical: bool = True) -> str:
    """Pure catalog SQL producing today's versioned `_group:g<key12>.<members12>` unit_ref per group."""
    dedup = dedup_group_members_sql(f"({member_sql})", group_by, canonical=canonical)
    return f"SELECT unit_ref FROM ({group_calls_sql(f'({dedup})', group_by)})"


def _select_calls(spec: RunSpec) -> None:
    """Resolve a selection tool's input into its calls: one per group of `spec.group_by`, or one over everything
    (even when nothing is selected). `spec.sel_table` holds each call's versioned group_ref, order, key values and
    member count; `spec.group_map_table` maps each call to its members."""
    assert spec.source is not None
    con, src = spec.con, spec.source
    names, ref_idx, is_text, types = _ref_column(spec)
    missing = [c for c in spec.group_by if c not in names]
    if missing:
        raise LaceleafError("invalid_argument", f"group_by column(s) {', '.join(missing)} are not in the selection")
    proj = ", ".join([f"{q(names[ref_idx])} AS unit_ref", *(q(c) for c in spec.group_by)])
    spec.group_keys_types = [[c, types[c]] for c in spec.group_by]
    # The one order of the members: a selection with its own order keeps it; any other comes in the canonical order.
    canonical = src.name is not None or not src.ordered
    if src.bound_sql is not None:
        spec.group_current_sql = current_group_refs_sql(
            f"SELECT {proj} FROM ({src.bound_sql})", spec.group_by, canonical=canonical
        )
    raw, calls, spec.group_map_table = (f"_laceleaf.{p}_{id(spec)}" for p in ("selraw", "sel", "gmap"))
    keys = [q(c) for c in spec.group_by]
    rows = _source_rows(spec, proj)
    try:
        con.execute(f"CREATE OR REPLACE TABLE {raw} AS {dedup_group_members_sql(rows, spec.group_by, canonical=canonical)}")
    except duckdb.Error as e:
        raise LaceleafError("invalid_sql", f"over= could not be read: {e}") from e
    finally:
        con.execute(f"DROP TABLE IF EXISTS {rows}")
    spec.sel_table = raw   # verify every member is current, and find the relations they live in
    try:
        _verify_current_refs(spec, is_text)
        row = spec.one(f"SELECT count(*) FROM {raw}")
        spec.group_member_count = int(row[0]) if row else 0
        # Without group_by the aggregate has no GROUP BY, so even no members make one call.
        extra = f", min(_laceleaf_ord) AS _laceleaf_ord, count(unit_ref) AS _laceleaf_n{''.join(f', {k}' for k in keys)}"
        if spec.has_plugin_parts:
            extra += ", " + _member_sig("unit_ref", "_laceleaf_part_sig") + " AS _laceleaf_part_sig"
        con.execute(f"CREATE OR REPLACE TABLE {calls} AS {group_calls_sql(raw, spec.group_by, extra_select=extra)}")
        join_on = " AND ".join(f"r.{k} IS NOT DISTINCT FROM g.{k}" for k in keys) or "true"
        con.execute(f"CREATE OR REPLACE TABLE {spec.group_map_table} AS SELECT g.unit_ref AS group_ref, "
                    f"r.unit_ref AS member_ref, r._laceleaf_ord FROM {raw} r JOIN {calls} g ON {join_on}")
    finally:
        con.execute(f"DROP TABLE IF EXISTS {raw}")
        spec.sel_table = calls
    spec.sel_sql = f"SELECT unit_ref FROM {calls}"


def members_sql(spec: RunSpec, group_ref: str | None = None) -> str:
    """The members of a selection run's calls (of one call, given its group_ref), with their selection order."""
    where = f" WHERE group_ref = {lit(group_ref)}" if group_ref is not None else ""
    return f"SELECT member_ref AS unit_ref, _laceleaf_ord FROM {spec.group_map_table}{where}"


def _freeze_source(spec: RunSpec) -> None:
    """Materialize a non-materialized SQL query or view once on `spec.con` so planning and execution see one snapshot."""
    src = spec.source
    if src is None or spec.pin is None:
        return
    if src.scratch is not None or src.handle is not spec.pin:
        return
    if src.name is not None and spec.kind(src.name) != "view":
        return
    # Validate unit_ref presence/uniqueness before CTAS, which would rename duplicate columns.
    _ref_column(spec)
    scratch = f"_laceleaf.rebound_{id(spec)}"
    try:
        spec.con.execute("CREATE SCHEMA IF NOT EXISTS _laceleaf")
        spec.con.execute(f"CREATE OR REPLACE TABLE {scratch} AS SELECT * FROM ({src.sql})")
    except duckdb.Error as e:
        raise LaceleafError("invalid_sql", f"over= could not be read: {e}") from e
    spec.source = replace(
        src,
        con=spec.con,
        scratch=scratch,
        sql=f"SELECT * FROM {scratch}",
    )


def select_units(spec: RunSpec) -> None:
    """Resolve the bound selection to distinct unit_refs, and refuse any that are not current."""
    assert spec.source is not None
    _freeze_source(spec)
    if spec.selection:
        _select_calls(spec)
        return
    src = spec.source
    if src.name is not None and spec.kind(src.name) != "view":
        spec.homes = [src.name]   # a relation's own name selects exactly what is current in it
        spec.sel_sql = f"SELECT unit_ref FROM {duckdb_ref(src.name, spec.relations.get(src.name))}"
        return
    names, ref_idx, is_text, _ = _ref_column(spec)
    rows = _source_rows(spec, f"{q(names[ref_idx])} AS unit_ref, row_number() OVER () AS _laceleaf_ord")
    spec.sel_table = f"_laceleaf.sel_{id(spec)}"
    try:
        spec.con.execute(f"CREATE OR REPLACE TABLE {spec.sel_table} AS SELECT unit_ref::VARCHAR AS unit_ref, "
                         f"min(_laceleaf_ord) AS _laceleaf_ord FROM {rows} GROUP BY unit_ref::VARCHAR")
    except duckdb.Error as e:
        raise LaceleafError("invalid_sql", f"over= could not be read: {e}") from e
    finally:
        spec.con.execute(f"DROP TABLE IF EXISTS {rows}")
    _verify_current_refs(spec, is_text)
    cols = "unit_ref, _laceleaf_part_sig" if spec.has_plugin_parts else "unit_ref"
    spec.sel_sql = f"SELECT {cols} FROM {spec.sel_table}"


# ---- source keys and validation --------------------------------------------------------------------------------

FILE_UNIT_KEYS: dict[str, list[list[str]]] = {
    "file": [["file", "VARCHAR"]],
    "page": [["file", "VARCHAR"], ["page", "BIGINT"]],
    "clip": [["file", "VARCHAR"], ["clip_step", "DOUBLE"], ["clip_t0", "DOUBLE"], ["clip_t1", "DOUBLE"]],
    "plugin unit": [["file", "VARCHAR"], ["unit_id", "VARCHAR"]],
    # A row-defined clip's own keys, after those of the saved row it came from.
    "row clip": [["file", "VARCHAR"], ["clip_t0", "DOUBLE"], ["clip_t1", "DOUBLE"]],
    "region": [
        ["file", "VARCHAR"],
        ["page", "BIGINT"],
        ["x0", "DOUBLE"],
        ["y0", "DOUBLE"],
        ["x1", "DOUBLE"],
        ["y1", "DOUBLE"],
    ],
}
# A chunk's own keys, after those of the unit it was cut from.
CHUNK_KEYS: list[list[str]] = [["chunk_field", "VARCHAR"], ["char_start", "BIGINT"], ["char_end", "BIGINT"]]
# A region's own spatial keys, after those of the saved row it came from.
REGION_KEYS: list[list[str]] = FILE_UNIT_KEYS["region"]
ROW_CLIP_KEYS: list[list[str]] = FILE_UNIT_KEYS["row clip"]


def _file_unit_kind(spec: RunSpec, home: str, sel_sql: str) -> str | None:
    """The one unit kind the selection takes from file collection `home`, refusing a mix."""
    prefix = unit_prefix(spec.relations, home)
    esc = prefix.replace(".", "[.]")
    file_pat, clip_pat, plug_pat, reg_pat = (
        lit(p.format(esc)) for p in (FILE_UNIT, CLIP_UNIT, PLUGIN_UNIT, REGION_UNIT)
    )
    row = spec.one(
        f"SELECT bool_or(regexp_matches(unit_ref, {file_pat}) AND regexp_extract(unit_ref, {file_pat}, 2) = '' "
        f"AND NOT regexp_matches(unit_ref, {clip_pat}) AND NOT regexp_matches(unit_ref, {plug_pat}) "
        f"AND NOT regexp_matches(unit_ref, {reg_pat})), "
        f"bool_or(regexp_matches(unit_ref, {file_pat}) AND regexp_extract(unit_ref, {file_pat}, 2) <> ''), "
        f"bool_or(regexp_matches(unit_ref, {clip_pat})), bool_or(regexp_matches(unit_ref, {plug_pat})), "
        f"bool_or(regexp_matches(unit_ref, {reg_pat})) "
        f"FROM ({sel_sql}) WHERE split_part(unit_ref, ':', 1) = {lit(prefix)}"
    )
    flags = [bool(x) for x in row] if row else [False] * 5
    present = [k for k, f in zip(("file", "page", "clip", "plugin unit", "region"), flags, strict=True) if f]
    if len(present) > 1:
        raise LaceleafError("columns_differ", f"selection for layer {spec.into!r} mixes {' and '.join(present)} units "
                                           f"from {home!r}; use separate layers so each keeps one natural key")
    return present[0] if present else None


def _columns_unit_kind(cols: Collection[str]) -> str:
    """The file unit kind a selection of file units holds, read from its columns."""
    if {"t0", "t1", "_target_ref"} <= set(cols):   # a row clip's source row may also carry a box
        return "row clip"
    if {"x0", "y0", "x1", "y1"} <= set(cols):
        return "region"
    return "page" if "page" in cols else "clip" if "clip_step" in cols else "plugin unit" if "unit_id" in cols else "file"


def _layer_unit_kind(desc: RelationDescriptor | None) -> str | None:
    if desc is not None and desc.meta.get("filled") is False:
        return None
    names = {c for c, _ in layer_source_keys(desc)}
    if "file" not in names:
        return None
    if {"x0", "y0", "x1", "y1"} <= names:
        return "region"
    return "page" if "page" in names else "clip" if "clip_step" in names else "plugin unit" if "unit_id" in names else "file"


def layer_source_keys(desc: RelationDescriptor | None) -> list[list[str]]:
    return [list(k) for k in (desc.meta.get("source_keys") or ())] if desc is not None else []  # type: ignore[union-attr]


def layer_columns(desc: RelationDescriptor | None) -> list[list[str]]:
    """A layer's tool columns: its schema without the fixed and source-key columns."""
    if desc is None:
        return []
    skip = {c.lower() for c in LAYER_FIXED} | {k.lower() for k, _ in layer_source_keys(desc)}
    return [[c, t] for c, t in desc.schema if c.lower() not in skip and not c.startswith("_laceleaf")]


def is_selection_layer(desc: RelationDescriptor | None) -> bool:
    return bool(desc is not None and desc.meta.get("selection"))


def _selection_has_chunks(spec: RunSpec) -> bool:
    """Whether any selected `unit_ref` in `spec.sel_sql` is a chunk reference (skips regex macro when no `~` exists)."""
    if not spec.homes or spec.sel_has_tilde is False:
        return False
    if spec.sel_has_tilde is None:
        row = spec.one(f"SELECT bool_or(contains(unit_ref, '~')) FROM ({spec.sel_sql})")
        spec.sel_has_tilde = bool(row and row[0])
        if not spec.sel_has_tilde:
            return False
    row = spec.one(f"SELECT bool_or(chunk_parent(unit_ref) IS NOT NULL) FROM ({spec.sel_sql})")
    return bool(row and row[0])


def _selection_has_regions(spec: RunSpec, *, clips: bool = False) -> bool:
    """Whether any selected `unit_ref` in `spec.sel_sql` is a region reference, or with `clips` a row-defined clip
    (skips regex macro when no `^` exists)."""
    if not spec.homes or spec.sel_has_caret is False:
        return False
    if spec.sel_has_caret is None:
        row = spec.one(f"SELECT bool_or(contains(unit_ref, '^')) FROM ({spec.sel_sql})")
        spec.sel_has_caret = bool(row and row[0])
        if not spec.sel_has_caret:
            return False
    row = spec.one(f"SELECT bool_or(region_parent(unit_ref) IS NOT NULL AND {'' if clips else 'NOT '}"
                   f"contains(unit_ref, '^t.')) FROM ({spec.sel_sql})")
    return bool(row and row[0])


def _empty_selection(spec: RunSpec) -> tuple[list[str], set[str], list[list[str]]]:
    """For an empty selection: the one input that names its home (none when ambiguous; a filter table in a join
    never supplies unit refs), its lower-cased columns, and the keys of file units built over typed empty file
    rows, which read no relation, so their columns say the unit kind."""
    assert spec.source is not None
    cols = {d[0].lower() for d in spec.source.con.execute(f"SELECT * FROM ({spec.source.sql}) LIMIT 0").description}
    inputs = [d for d in spec.source.deps if spec.kind(d) in ("table", "collection", "layer")]
    file_keys = FILE_UNIT_KEYS[_columns_unit_kind(cols)] if not spec.source.deps and {"unit_ref", "file"} <= cols else []
    return (inputs if len(inputs) == 1 else []), cols, file_keys


class _SourceKeyBuilder:
    __slots__ = ("by_lower", "into", "keys", "multi")

    def __init__(self, into: str | None, multi: bool) -> None:
        self.into = into
        self.multi = multi
        self.keys: list[list[str]] = []
        self.by_lower: dict[str, tuple[str, str]] = {}

    def add(self, name: str, duck_type: str, *, synthetic: bool = False) -> None:
        low = name.lower()
        if low in {c.lower() for c in LAYER_FIXED}:
            return
        if low == "source" and self.multi and not synthetic:
            raise LaceleafError("name_collision", f"multi-source layer {self.into!r} reserves 'source' as its collection "
                                               f"discriminator, which collides with an existing or source key column named 'source'")
        if (existing := self.by_lower.get(low)) is not None:
            if existing != (name, duck_type):
                raise LaceleafError("columns_differ", f"source key column {name!r} ({duck_type}) conflicts with existing "
                                                   f"key {existing[0]!r} ({existing[1]}) in layer {self.into!r}")
            return
        self.by_lower[low] = (name, duck_type)
        self.keys.append([name, duck_type])


def _add_home_source_keys(
    spec: RunSpec,
    builder: _SourceKeyBuilder,
    homes: Sequence[str],
    cols: set[str],
    *,
    empty: bool,
    expected: str | None,
) -> None:
    for home in homes:
        desc, kind = spec.relations[home], spec.kind(home)
        if kind == "table":
            types = dict(desc.schema)
            for k in desc.keys:
                builder.add(k, types.get(k, "VARCHAR"))
        elif kind == "collection":
            unit_kind = _file_unit_kind(spec, home, spec.sel_sql)
            if unit_kind is None and empty:
                unit_kind = _columns_unit_kind(cols)
            if unit_kind is not None:
                if expected is not None and unit_kind != expected:
                    raise LaceleafError("columns_differ", f"layer {spec.into!r} already holds {expected} units and cannot "
                                                       f"also hold {unit_kind} units; use a separate layer")
                expected = unit_kind
            for name, duck_type in FILE_UNIT_KEYS[unit_kind or "file"]:
                builder.add(name, duck_type)
        elif kind == "layer":
            for name, duck_type in layer_source_keys(desc):
                builder.add(name, duck_type)


def _resolve_source_keys(spec: RunSpec, entry: RelationDescriptor | None) -> tuple[list[list[str]], bool]:
    """Compute `(source_keys, source_discriminator)` for a per-unit run (group keys for a selection run)."""
    if spec.selection:
        return [list(pair) for pair in spec.group_keys_types], False
    prior = [str(s) for s in entry.meta.get("sources") or ()] if entry is not None else []   # type: ignore[union-attr]
    multi = len(dict.fromkeys([*prior, *spec.homes])) > 1
    builder = _SourceKeyBuilder(spec.into, multi)
    if multi:
        builder.add("source", "VARCHAR", synthetic=True)
    unfilled = entry is not None and entry.meta.get("filled") is False
    file_unit_key_names = {c for cols in FILE_UNIT_KEYS.values() for c, _ in cols}
    prior_keys = [
        pair for pair in layer_source_keys(entry)
        if not (unfilled and pair[0] in file_unit_key_names)
    ]
    prior_synthetic = bool(entry is not None and entry.meta.get("source_discriminator"))
    for name, duck_type in prior_keys:
        builder.add(name, duck_type, synthetic=(name == "source" and prior_synthetic))
    expected = _layer_unit_kind(entry)
    # An empty selection names no homes; its inputs say which keys the rows it may later hold will carry.
    empty = not spec.homes and entry is None and spec.source is not None
    homes, cols, file_keys = _empty_selection(spec) if empty else (spec.homes, set(), [])
    empty = empty and bool(homes)
    for name, duck_type in file_keys:
        builder.add(name, duck_type)
    _add_home_source_keys(spec, builder, homes, cols, empty=empty, expected=expected)
    chunked = {n for n, _ in CHUNK_KEYS} <= cols if empty else _selection_has_chunks(spec)
    if chunked:
        for name, duck_type in CHUNK_KEYS:
            builder.add(name, duck_type)
    clipped = {"t0", "t1", "file", "_target_ref"} <= cols if empty else _selection_has_regions(spec, clips=True)
    regioned = ({"x0", "y0", "x1", "y1", "file"} <= cols and not clipped) if empty else _selection_has_regions(spec)
    for found, keys in ((regioned, REGION_KEYS), (clipped, ROW_CLIP_KEYS)):
        for name, duck_type in keys if found else ():
            if name.lower() not in builder.by_lower:
                builder.add(name, duck_type)
    return builder.keys, multi


def _check_source_key_collisions(spec: RunSpec, existing_columns: Sequence[Sequence[str]] = ()) -> None:
    key_names = {k.lower() for k, _ in spec.source_keys}
    clashes = sorted({n for n, _ in [*spec.columns, *existing_columns] if n.lower() in key_names})
    if clashes:
        target = (f"recipe {spec.recipe!r}" if spec.recipe is not None
                  else f"layer {spec.into!r}" if spec.into is not None else "in-memory result")
        raise LaceleafError("name_collision", f"column(s) {', '.join(clashes)} in {target} reuse source natural key "
                                           f"name(s); laceleaf already carries them from the source — omit them from "
                                           f"columns= or rename them")


def _describe(spec: RunSpec, ref: str) -> set[str]:
    return {str(r[0]) for r in spec.con.execute(f"DESCRIBE SELECT * FROM {ref}").fetchall()}


def _ref_sql(spec: RunSpec, name: str) -> str:
    return attach.sql_name(spec.bucket, name, spec.pin.rev if spec.pin else None) or duckdb_ref(
        name, spec.relations.get(name)
    )


def _whole_ref_fingerprint(spec: RunSpec, name: str) -> str:
    return whole_ref_fingerprint(spec.con, _ref_sql(spec, name))


def _validate_using_inputs(spec: RunSpec) -> None:
    for name in spec.using:
        if spec.kind(name) != "layer" or spec.layer(name) is None:
            raise LaceleafError("unknown_name", f"there is no layer named {name!r} in this bucket")
        if is_selection_layer(spec.relations[name]):
            raise LaceleafError(
                "invalid_argument",
                f"layer {name!r} holds a selection tool's results, one per call, not one per unit, so it cannot be "
                f"a using= input; to read all of it in every call, use reference={name!r}",
            )


def _validate_reference_names(spec: RunSpec, rev: Revision | None) -> None:
    for name in spec.reference_names:
        if attach.split(spec.bucket, name, rev) is not None:
            attach.require(spec.bucket, name, rev)
        elif spec.kind(name) not in ("table", "layer", "view"):
            raise LaceleafError("unknown_name", f"there is no table, layer or view named {name!r} in this bucket")
        elif (
            (desc := spec.relations.get(name)) is not None
            and "stage" in desc.meta
            and stage_published_layer(spec.relations, name) is None
        ):
            raise LaceleafError(
                "needs_refresh",
                f"recipe {name!r} has not been refreshed yet; call b.refresh({name!r}) first",
            )


def _keyed_ref_check_homes(spec: RunSpec) -> list[str]:
    if spec.homes or spec.source is None:
        return list(spec.homes)
    inputs = list(
        dict.fromkeys(
            r
            for d in spec.source.deps
            if d in spec.relations
            for r in refresh_order(spec.relations, d)
            if spec.kind(r) in ("table", "collection", "layer") and not r.startswith("_probe")
        )
    )
    return inputs if len(inputs) == 1 else []


def _validate_keyed_references(spec: RunSpec) -> None:
    src_cols: set[str] | None = None
    for ref_name, (left, right) in spec.reference_keys.items():
        if right not in _describe(spec, _ref_sql(spec, ref_name)):
            raise LaceleafError("invalid_argument", f"keyed reference {ref_name!r} has no column {right!r}")
        if spec.selection:
            continue
        if src_cols is None:
            if spec.source is not None:
                con_for_src = spec.source.con or spec.con
                src_cols = {
                    str(r[0]) for r in con_for_src.execute(f"DESCRIBE SELECT * FROM ({spec.source.sql})").fetchall()
                }
            else:
                src_cols = set()
        if left in src_cols:
            continue
        check_homes = _keyed_ref_check_homes(spec)
        if not check_homes:
            raise LaceleafError("invalid_argument", f"keyed reference column {left!r} is not in the selection")
        for home in check_homes:
            if left not in _describe(spec, duckdb_ref(home, spec.relations.get(home))):
                raise LaceleafError("invalid_argument", f"keyed reference column {left!r} is not in source {home!r}")


def _validate_declared_inputs(spec: RunSpec) -> None:
    rev = spec.pin.rev if spec.pin else None
    resolve = {n: resolve_name(rev, n, project=spec.project) or n for n in (*spec.using, *spec.reference_names)} if rev else {}
    spec.using = [resolve.get(n, n) for n in spec.using]
    spec.reference_keys = {resolve.get(n, n): v for n, v in spec.reference_keys.items()}
    spec.reference_names = [resolve.get(n, n) for n in spec.reference_names]
    _validate_using_inputs(spec)
    _validate_reference_names(spec, rev)
    _validate_keyed_references(spec)


def compute_run_signature(spec: RunSpec) -> None:
    """Populate `spec.held`, `spec.recipe_sig`, and `spec.run_sig` from the pinned revision's reference identities."""
    held: list[list[Any]] = []
    for n in spec.reference_names:
        if n in spec.reference_keys:
            held.append([n, "keyed", *spec.reference_keys[n]])
        elif (edition := attach.pin(spec.bucket, n, spec.pin.rev if spec.pin else None)) is not None:
            held.append([n, "edition", edition])
        elif (published := stage_published_layer(spec.relations, n)) is not None:
            held.append([n, "stage", published, _whole_ref_fingerprint(spec, n)])
        else:
            held.append([n, _transitive_identity(spec.relations, n)])
    spec.held = held
    signed = spec.signed_names
    parts: list[Any] = [spec.tool.settings_sig, [signed.get(n, n) for n in spec.using],
                        [signed.get(n, n) for n in spec.reference_names]]
    if spec.reference_keys:
        parts.append([[signed.get(n, n), list(k)] for n, *k in spec.keyed_ref_list()])
    if spec.group_by:
        parts.append(list(spec.group_by))
    if named := spec.named_inputs():
        parts.append({"named_inputs": list(named.values())})
    spec.recipe_sig = digest(*parts)
    spec.run_sig = digest(spec.recipe_sig, spec.held)


def _validate_tool_bindings(spec: RunSpec, entry: RelationDescriptor | None = None) -> None:
    if spec.tool.bindings is None:
        return
    layer_cols: set[str] = {c for c, _ in spec.source_keys} | {c for c, _ in spec.columns}
    layer_cols.update(("unit_ref", "input_unit_ref", "key"))
    if has_cite(spec.columns):
        layer_cols.add("cite")
    if entry is not None:
        layer_cols.update(c for c, _ in entry.schema)
    normalize_bindings(spec.tool.bindings, columns=layer_cols)


def check_unsaved_inputs(spec: RunSpec) -> None:
    """Validate `using=` and `reference=` for an unsaved plan/run without claiming a layer name."""
    _validate_declared_inputs(spec)
    spec.columns = spec.tool.columns
    spec.source_keys, spec.source_discriminator = _resolve_source_keys(spec, None)
    _check_source_key_collisions(spec)
    _validate_tool_bindings(spec)
    compute_run_signature(spec)


def _root_recipe_name(relations: Mapping[str, RelationDescriptor], name: str) -> str | None:
    """Canonical name of a root recipe matching `name` (case-insensitively), or None."""
    desc = relations.get(name)
    if desc is not None and desc.meta.get("stage") == ["main", name]:
        return name
    low = name.lower()
    for rel_name, rel_desc in relations.items():
        stage = rel_desc.meta.get("stage")
        if (
            isinstance(stage, list)
            and len(stage) == 2
            and stage[0] == "main"
            and rel_name == stage[1]
            and rel_name.lower() == low
        ):
            return rel_name
    state = relations.get("_laceleaf_recipes")
    if state is not None and isinstance(state.meta.get("projects"), dict):
        root = state.meta["projects"].get("main")
        if isinstance(root, dict) and isinstance(root.get("names"), dict):
            for rec_name in root["names"]:
                if str(rec_name).lower() == low:
                    return str(rec_name)
    return None


def _taken_layer_names(relations: Mapping[str, RelationDescriptor]) -> set[str]:
    """Lower-cased names SQL already resolves in `main` (excluding `_laceleaf*` internal metadata tables)."""
    taken: set[str] = set()
    for rel_name, desc in relations.items():
        if rel_name.startswith("_laceleaf"):
            continue
        taken.add(rel_name.lower())
        if desc.policy != "view" and desc.cite_columns:
            taken.add(evidence_name(rel_name).lower())
        if desc.policy == "derived":
            taken.add(f"{rel_name}_status".lower())
        if (
            isinstance(desc.meta.get("stage"), list)
            and len(desc.meta["stage"]) == 2
            and desc.meta["stage"][0] == "main"
            and rel_name == desc.meta["stage"][1]
        ):
            taken.add(f"{rel_name}_status".lower())
            taken.add(evidence_name(rel_name).lower())
    att_desc = relations.get("_laceleaf_attachments")
    if att_desc is not None and isinstance(att_desc.meta.get("attachments"), dict):
        taken.update(str(alias).lower() for alias in att_desc.meta["attachments"])
    return taken


def _check_new_layer_name(spec: RunSpec, into: str) -> None:
    if (recipe_name := _root_recipe_name(spec.relations, into)) is not None:
        raise LaceleafError(
            "name_collision",
            f"the name {into!r} belongs to a recipe, which writes that layer. To see what it would "
            f'rerun, use b.plan("{recipe_name}"); to rerun it, b.refresh("{recipe_name}")',
        )
    wanted = {into.lower(), f"{into}_status".lower(), evidence_name(into).lower()}
    if wanted & _taken_layer_names(spec.relations):
        raise LaceleafError(
            "name_collision",
            f"the name {into!r} is taken: another table, layer, collection, "
            f"status view, or evidence view has it, or differs from it only by case",
        )


def _check_doc_column_collisions(spec: RunSpec, into: str) -> None:
    doc_names = [f"{into}.{col}" for col, kind in spec.columns if kind == "doc"]
    if not doc_names:
        return
    from . import recipes

    assert spec.pin is not None
    recipes.check_binding_names(recipes.Ctx(spec.bucket, spec.pin.rev), doc_names)
    for doc_name in doc_names:
        targets = {doc_name.lower(), f"_files__{doc_name}".lower()}
        for rel_name, desc in spec.relations.items():
            if "stage" in desc.meta:
                continue
            if rel_name.lower() in targets and desc.meta.get("made_for") != into:
                raise LaceleafError("name_collision", f"{doc_name!r} would name two relations")


def check_layer(spec: RunSpec) -> None:
    """Refusals that depend on the bucket's state, plus input signatures. Writes nothing."""
    into = spec.into
    assert into is not None
    entry = spec.layer(into)
    if entry is None:
        _check_new_layer_name(spec, into)
    _validate_declared_inputs(spec)
    inputs = [*spec.homes, *spec.using, *(n for n in spec.reference_names if n in spec.relations)]
    if spec.source is not None:
        inputs += spec.source.deps
    if any(into in refresh_order(spec.relations, n) for n in inputs if n in spec.relations):
        raise LaceleafError("invalid_argument", f"layer {into!r} cannot be built from itself")
    if entry is not None and is_selection_layer(entry) != spec.selection:
        kind = "a selection tool" if is_selection_layer(entry) else "a per-unit tool"
        raise LaceleafError("invalid_argument", f"layer {into!r} holds the results of {kind}; use another layer")
    if entry is not None and spec.selection and list(entry.meta.get("group_by") or []) != list(spec.group_by):
        raise LaceleafError("invalid_argument", f"layer {into!r} is grouped by {entry.meta.get('group_by')}; use another layer")
    spec.columns = spec.tool.columns
    spec.source_keys, spec.source_discriminator = _resolve_source_keys(spec, entry)
    _check_doc_column_collisions(spec, into)
    existing = layer_columns(entry)
    _check_source_key_collisions(spec, existing)
    # Columns are matched by name. A layer gains the columns a tool adds; a name keeps the type it has.
    have = {n.lower(): (n, t) for n, t in existing}
    declared = {n: arrow_to_duck(col_arrow_type(t)) for n, t in spec.columns}
    clash = {n: t for n, t in declared.items() if have.get(n.lower(), (n, t)) != (n, t)}
    if clash:
        raise LaceleafError(
            "columns_differ",
            f"layer {into!r} already has column(s) {dict(have[n.lower()] for n in clash)}; this tool declares "
            f"{clash}. A column keeps its type and spelling: use a new column or a new layer",
        )
    _validate_tool_bindings(spec, entry)
    compute_run_signature(spec)


# ---- prior state and inputs ------------------------------------------------------------------------------------

# What a plan reads from `<layer>_status`, one row per unit the layer was asked about (latest attempt): the unit
# at the version it ran, its visible state, the attempt whose results are visible (`live`, NULL for none), and the
# signatures of what made them. `stale` marks results made from inputs that have changed since.
STATUS_COLUMNS: tuple[tuple[str, str], ...] = (*STATUS_VIEW_COLUMNS[:13], ("stale", "BOOLEAN"))


def _status_col_expr(col: str, dtype: str, col_map: Mapping[str, tuple[str, str]]) -> str:
    hit = col_map.get(col.lower())
    if hit is None:
        return f"NULL::{dtype} AS {q(col)}"
    actual, actual_type = hit
    ref = q(actual)
    return f"CAST({ref} AS {dtype}) AS {q(col)}" if actual_type != dtype else f"{ref} AS {q(col)}"


def _status_base_sql(name_ref: str, sdesc: RelationDescriptor, empty: str, cols: str) -> str:
    if not sdesc.schema:
        return (f"SELECT {cols}, coalesce(stale, false) OR state = {lit(UnitState.OUT_OF_DATE)} AS stale "
                f"FROM ({empty} UNION ALL BY NAME SELECT * FROM {name_ref})")
    s_map = {c.lower(): (c, t.upper()) for c, t in sdesc.schema}
    proj = [_status_col_expr(c, t, s_map) for c, t in STATUS_COLUMNS if c != "stale"]
    state_hit = s_map.get("state")
    state_val = (
        f"CAST({q(state_hit[0])} AS VARCHAR)" if state_hit and state_hit[1] != "VARCHAR"
        else q(state_hit[0]) if state_hit
        else "NULL::VARCHAR"
    )
    stale_hit = s_map.get("stale")
    if stale_hit is not None:
        stale_val = f"CAST({q(stale_hit[0])} AS BOOLEAN)" if stale_hit[1] != "BOOLEAN" else q(stale_hit[0])
        proj.append(f"coalesce({stale_val}, false) OR {state_val} = {lit(UnitState.OUT_OF_DATE)} AS stale")
    else:
        proj.append(f"{state_val} = {lit(UnitState.OUT_OF_DATE)} AS stale")
    return f"SELECT {', '.join(proj)} FROM {name_ref}"


def status_sql(spec: RunSpec, layer: str) -> str:
    """Every unit `layer` was asked about, latest attempt each, with `STATUS_COLUMNS` (empty before its first run)."""
    empty = "SELECT " + ", ".join(f"NULL::{t} AS {q(c)}" for c, t in STATUS_COLUMNS) + " WHERE false"
    name = f"{layer}_status"
    sdesc = spec.relations.get(name)
    if sdesc is None:
        return f"SELECT *, NULL::VARCHAR AS source_sig FROM ({empty})"
    cols = ", ".join(q(c) for c, _ in STATUS_COLUMNS if c != "stale")
    name_ref = duckdb_ref(name, sdesc)
    backing = f"_status__{layer}"
    bdesc = spec.relations.get(backing)
    has_source_sig = bdesc is not None and any(c == "_laceleaf_source_sig" for c, _ in bdesc.schema)
    base_cur = _status_base_sql(name_ref, sdesc, empty, cols)
    if bdesc is None or is_selection_layer(spec.layer(layer)):
        if has_source_sig and bdesc is not None:
            return (
                f"SELECT _c.*, _ss._laceleaf_source_sig AS source_sig FROM ({base_cur}) _c "
                f"LEFT JOIN (SELECT input_unit_ref, _laceleaf_source_sig FROM {duckdb_ref(backing, bdesc)}) _ss "
                f"ON _ss.input_unit_ref = _c.unit_ref"
            )
        return f"SELECT _c.*, NULL::VARCHAR AS source_sig FROM ({base_cur}) _c"
    backing_ref = duckdb_ref(backing, bdesc)
    b_map = {c.lower(): (c, t.upper()) for c, t in bdesc.schema}
    has_b_cols = "input_unit_ref" in b_map and "live" in b_map
    ctes = [f"_sv AS MATERIALIZED ({base_cur})"]
    if has_source_sig and has_b_cols:
        bk_names = dict.fromkeys(
            b_map[k][0]
            for k in ("input_unit_ref", *(c for c, _ in STATUS_COLUMNS if c not in ("unit_ref", "stale")), "_laceleaf_source_sig")
            if k in b_map
        )
        ctes.append(f"_bk AS MATERIALIZED (SELECT {', '.join(q(c) for c in bk_names)} FROM {backing_ref})")
        bk_src = "_bk"
    else:
        bk_src = backing_ref
    if has_source_sig:
        cur = (
            f"SELECT _c.*, _ss._laceleaf_source_sig AS source_sig FROM _sv _c "
            f"LEFT JOIN (SELECT input_unit_ref, _laceleaf_source_sig FROM {bk_src}) _ss "
            f"ON _ss.input_unit_ref = _c.unit_ref"
        )
    else:
        cur = "SELECT _c.*, NULL::VARCHAR AS source_sig FROM _sv _c"
    sup_src_sig = "_laceleaf_source_sig" if has_source_sig else "NULL::VARCHAR"
    # Superseded live rows omitted from `<layer>_status` still supply `input changed` rerun reasons in `plan_sql`.
    if has_b_cols:
        in_ref_actual, in_ref_type = b_map["input_unit_ref"]
        sup_unit = (
            f"CAST({q(in_ref_actual)} AS VARCHAR) AS {q('unit_ref')}"
            if in_ref_type != "VARCHAR"
            else f"{q(in_ref_actual)} AS {q('unit_ref')}"
        )
        sup_cols = [
            sup_unit,
            *(_status_col_expr(c, t, b_map) for c, t in STATUS_COLUMNS if c not in ("unit_ref", "stale")),
            "true AS stale",
            f"{sup_src_sig} AS source_sig",
        ]
        superseded = (
            f"SELECT {', '.join(sup_cols)} FROM {bk_src} "
            f"WHERE live IS NOT NULL AND input_unit_ref NOT IN (SELECT unit_ref FROM _sv)"
        )
    else:
        superseded = (
            f"SELECT {cols}, true AS stale, {sup_src_sig} AS source_sig FROM ("
            f"{empty} UNION ALL BY NAME SELECT input_unit_ref AS unit_ref, * EXCLUDE (unit_ref, input_unit_ref) "
            f"FROM {bk_src} "
            f"WHERE live IS NOT NULL AND input_unit_ref NOT IN (SELECT unit_ref FROM _sv))"
        )
    return f"WITH {', '.join(ctes)} {cur} UNION ALL {superseded}"


def _member_sig(member: str, sig: str) -> str:
    return f"coalesce(substr(md5(string_agg({member} || '=' || {sig}, '|' ORDER BY {member})), 1, 16), '')"


def _keyed_ref_sigs(spec: RunSpec, alias: str, groups_table: str | None = None) -> tuple[list[str], list[str]]:
    """`(joins, sig_exprs)`: per unit, a fingerprint of the keyed reference rows its key matches."""
    keyed_refs = spec.keyed_ref_list()
    if not keyed_refs:
        return [], []
    joins: list[str] = []
    sigs: list[str] = []
    src_con = (spec.source.con or spec.con) if spec.source is not None else spec.con
    src_cols = (
        {str(r[0]) for r in src_con.execute(f"DESCRIBE SELECT * FROM ({spec.source.sql})").fetchall()}
        if (groups_table is None and spec.source is not None)
        else set()
    )
    same_con = spec.source is not None and (not spec.source.scratch or spec.source.con is None or spec.source.con is spec.con)
    for i, (ref, left, right) in enumerate(keyed_refs):
        if groups_table is not None:
            keys_sql, on = f"SELECT unit_ref, {q(left)} AS _k FROM {groups_table}", f"{alias}.unit_ref"
        elif spec.source is not None and left in src_cols:
            if same_con:
                keys_sql = f"SELECT unit_ref, {q(left)} AS _k FROM ({spec.source.sql})"
            else:
                rk_tbl = f"_laceleaf.rk_{id(spec)}_{i}"
                if rk_tbl not in spec.ref_key_tables:
                    with closing(src_con.cursor()) as s_cur:
                        tbl = s_cur.sql(f"SELECT unit_ref, {q(left)} AS _k FROM ({spec.source.sql})").to_arrow_table()
                    with closing(spec.con.cursor()) as d_cur:
                        d_cur.execute("CREATE SCHEMA IF NOT EXISTS _laceleaf")
                        d_cur.register("_laceleaf_rk_src", tbl)
                        try:
                            spec.ref_key_tables.append(rk_tbl)
                            d_cur.execute(f"CREATE OR REPLACE TABLE {rk_tbl} AS SELECT * FROM _laceleaf_rk_src")
                        finally:
                            d_cur.unregister("_laceleaf_rk_src")
                keys_sql = f"SELECT unit_ref, _k FROM {rk_tbl}"
            on = f"{alias}.unit_ref"
        else:
            keys_sql = " UNION ALL ".join(
                f"SELECT unit_ref, {q(left)} AS _k FROM {duckdb_ref(h, spec.relations.get(h))}" for h in spec.homes
            ) or "SELECT NULL::VARCHAR AS unit_ref, NULL::VARCHAR AS _k WHERE false"
            on = owner_ref_sql(f"{alias}.unit_ref")
        fps = keyed_ref_fingerprints_sql(_ref_sql(spec, ref), right)
        joins += [f"LEFT JOIN ({keys_sql}) _uk{i} ON _uk{i}.unit_ref = {on}", f"LEFT JOIN ({fps}) _rf{i} ON _rf{i}._k = _uk{i}._k"]
        sigs.append(f"CASE WHEN _uk{i}._k IS NULL THEN 'NULL' ELSE coalesce(_rf{i}._fp, 'EMPTY') END")
    return joins, sigs


_PLAIN_SOURCE_SIG = "plain"
_FILE_VOLATILE_COLS: frozenset[str] = frozenset({"file", "blob"})


def _projection_delta_sql(home_alias: str, home_cols: set[str], cols: Sequence[str]) -> str:
    terms: list[str] = []
    for col in cols:
        qc = q(col)
        val_expr = (
            f"{lit(col)} || ':' || typeof(_psrc.{qc}) || ':' || "
            f"CASE WHEN _psrc.{qc} IS NULL THEN 'N' ELSE 'V:' || CAST(row(_psrc.{qc}) AS VARCHAR) END"
        )
        if col in home_cols:
            terms.append(
                f"CASE WHEN typeof(_psrc.{qc}) <> typeof({home_alias}.{qc}) "
                f"OR (_psrc.{qc} IS NULL) <> ({home_alias}.{qc} IS NULL) "
                f"OR CAST(row(_psrc.{qc}) AS VARCHAR) IS DISTINCT FROM CAST(row({home_alias}.{qc}) AS VARCHAR) "
                f"THEN {val_expr} END"
            )
        else:
            terms.append(val_expr)
    return f"concat_ws('|', {', '.join(terms)})"


def _materialize_proj_src_table(
    spec: RunSpec,
    src_con: duckdb.DuckDBPyConnection,
    proj: str,
    ref_col: str,
) -> str:
    assert spec.source is not None
    if spec.proj_src_table is None:
        psrc_tbl = f"_laceleaf.psrc_{id(spec)}"
        with closing(src_con.cursor()) as s_cur:
            tbl = s_cur.sql(
                f"SELECT {proj} FROM ({spec.source.sql}) "
                f"QUALIFY row_number() OVER (PARTITION BY {q(ref_col)}) = 1"
            ).to_arrow_table()
        with closing(spec.con.cursor()) as d_cur:
            d_cur.execute("CREATE SCHEMA IF NOT EXISTS _laceleaf")
            d_cur.register("_laceleaf_psrc", tbl)
            try:
                d_cur.execute(f"CREATE OR REPLACE TABLE {psrc_tbl} AS SELECT * FROM _laceleaf_psrc")
            finally:
                d_cur.unregister("_laceleaf_psrc")
        spec.proj_src_table = psrc_tbl
    return spec.proj_src_table


def _projection_source_join(
    spec: RunSpec,
    alias: str,
    has_row_homes: bool,
    has_file_homes: bool,
) -> tuple[str | None, list[str], list[str]]:
    if (
        spec.source is None
        or (spec.source.name is not None and spec.kind(spec.source.name) != "view")
        or not (has_file_homes or has_row_homes)
    ):
        return None, [], []
    src_con = spec.source.con or spec.con
    described = src_con.execute(f"DESCRIBE SELECT * FROM ({spec.source.sql})").fetchall()
    ref_col = next((str(c) for c, *_ in described if str(c).lower() == "unit_ref"), None)
    if ref_col is None:
        return None, [], []
    src_cols = sorted(str(c) for c, *_ in described if str(c).lower() != "unit_ref")
    file_proj_cols = [c for c in src_cols if c not in _FILE_VOLATILE_COLS]
    if not ((has_row_homes and src_cols) or (has_file_homes and file_proj_cols)):
        return None, src_cols, file_proj_cols
    proj = ", ".join([f"{q(ref_col)} AS _laceleaf_p_ref", *(q(c) for c in src_cols)])
    if spec.source.handle is spec.pin:
        src_expr = (
            f"(SELECT {proj} FROM ({spec.source.sql}) "
            f"QUALIFY row_number() OVER (PARTITION BY {q(ref_col)}) = 1)"
        )
    else:
        src_expr = _materialize_proj_src_table(spec, src_con, proj, ref_col)
    return f"LEFT JOIN {src_expr} _psrc ON _psrc._laceleaf_p_ref = {alias}.unit_ref", src_cols, file_proj_cols


def _file_home_sig_sql(
    spec: RunSpec,
    alias: str,
    file_homes: Sequence[str],
    file_proj_cols: Sequence[str],
) -> tuple[list[str], list[str]]:
    joins: list[str] = []
    cases: list[str] = []
    for j, fh in enumerate(file_homes):
        hdesc = spec.relations[fh]
        joins.append(f"LEFT JOIN {duckdb_ref(fh, hdesc)} _fs{j} ON _fs{j}.unit_ref = {alias}.unit_ref")
        base_expr = f"'f:' || coalesce(_fs{j}.mime, '') || '|' || coalesce(_fs{j}.kind, '')"
        if file_proj_cols:
            delta_sql = _projection_delta_sql(f"_fs{j}", {c for c, _ in hdesc.schema}, file_proj_cols)
            cases.append(
                f"CASE WHEN _fs{j}.unit_ref IS NOT NULL THEN "
                f"{base_expr} || coalesce('|p:' || md5(nullif({delta_sql}, '')), '') END"
            )
        else:
            cases.append(f"CASE WHEN _fs{j}.unit_ref IS NOT NULL THEN {base_expr} END")
    return joins, cases


def _row_home_sig_sql(
    spec: RunSpec,
    alias: str,
    row_homes: Sequence[str],
    src_cols: Sequence[str],
) -> tuple[list[str], list[str]]:
    if not (row_homes and src_cols):
        return [], []
    row_ref_expr = (
        f"CASE WHEN contains({alias}.unit_ref, '^') "
        f"THEN coalesce(region_parent({alias}.unit_ref), {alias}.unit_ref) "
        f"ELSE {alias}.unit_ref END"
    )
    joins: list[str] = []
    cases: list[str] = []
    for j, home in enumerate(row_homes):
        hdesc = spec.relations[home]
        joins.append(f"LEFT JOIN {duckdb_ref(home, hdesc)} _rh{j} ON _rh{j}.unit_ref = {row_ref_expr}")
        delta_sql = _projection_delta_sql(f"_rh{j}", {c for c, _ in hdesc.schema}, src_cols)
        cases.append(
            f"CASE WHEN _rh{j}.unit_ref IS NOT NULL THEN "
            f"coalesce('p:' || md5(nullif({delta_sql}, '')), {lit(_PLAIN_SOURCE_SIG)}) END"
        )
    return joins, cases


def _source_sig_sql(spec: RunSpec, alias: str) -> tuple[list[str], str]:
    """`(joins, source_sig_expr)` classifying each unit's source state.

    Bare tables/layers and narrow `SELECT unit_ref` projections share `'plain'` (or `'f:<mime>|<kind>'`
    for direct file-collection units) with zero extra projection-join overhead.
    """
    if spec.selection:
        return [], f"{lit(_PLAIN_SOURCE_SIG)} AS source_sig"
    file_homes = [
        h for h in spec.homes
        if h in spec.relations and public_kind(spec.relations[h]) == "collection"
    ]
    row_homes = [
        h for h in spec.homes
        if h in spec.relations and public_kind(spec.relations[h]) in ("table", "layer")
    ]
    proj_join, src_cols, file_proj_cols = _projection_source_join(
        spec, alias, bool(row_homes), bool(file_homes)
    )
    joins: list[str] = [proj_join] if proj_join is not None else []
    cases: list[str] = [f"'part:' || {alias}._laceleaf_part_sig"] if spec.has_plugin_parts else []
    file_joins, file_cases = _file_home_sig_sql(spec, alias, file_homes, file_proj_cols)
    row_joins, row_cases = _row_home_sig_sql(spec, alias, row_homes, src_cols)
    joins.extend(file_joins)
    joins.extend(row_joins)
    cases.extend(file_cases)
    cases.extend(row_cases)
    if cases:
        return joins, f"coalesce({', '.join(cases)}, {lit(_PLAIN_SOURCE_SIG)}) AS source_sig"
    return joins, f"{lit(_PLAIN_SOURCE_SIG)} AS source_sig"


def _unit_inputs_sql(spec: RunSpec, sel_sql: str, *, keyed: bool = True) -> str:
    joins, missing, sigs, lives = [], [], [], []
    for i, layer in enumerate(spec.using):
        joins.append(f"LEFT JOIN ({_frozen_status(spec, layer)}) u{i} "
                     f"ON u{i}.unit_ref = s.unit_ref AND u{i}.live IS NOT NULL AND NOT u{i}.stale")
        missing.append(f"u{i}.unit_ref IS NULL")
        sigs.append(f"u{i}.results_sig")
        lives.append(f", u{i}.live AS live{i}")
    if keyed:
        ref_joins, ref_sigs = _keyed_ref_sigs(spec, "s")
        joins += ref_joins
        sigs += ref_sigs
    src_joins, source_sig_sql = _source_sig_sql(spec, "s")
    joins += src_joins
    using_sig = f"concat_ws('|', {', '.join(sigs)})" if sigs else "''"
    return (f"SELECT s.unit_ref, {' OR '.join(missing) or 'false'} AS waiting, {using_sig} AS using_sig, "
            f"{source_sig_sql}{''.join(lives)} FROM ({sel_sql}) s {' '.join(joins)}")


def inputs_sql_for(spec: RunSpec) -> str:
    """SQL selecting each selected unit or group with its `waiting` flag and `using_sig`."""
    if not spec.selection:
        return _unit_inputs_sql(spec, spec.sel_sql)
    assert spec.sel_table is not None and spec.group_map_table is not None
    ref_joins, ref_sigs = _keyed_ref_sigs(spec, "g", spec.sel_table)
    agg = "SELECT NULL::VARCHAR AS group_ref, false AS waiting, '' AS _member_sig WHERE false"
    if spec.using:
        members = f"SELECT DISTINCT member_ref AS unit_ref FROM {spec.group_map_table}"
        agg = (f"SELECT m.group_ref, bool_or(mi.waiting) AS waiting, {_member_sig('m.member_ref', 'mi.using_sig')} "
               f"AS _member_sig FROM {spec.group_map_table} m JOIN ({_unit_inputs_sql(spec, members, keyed=False)}) mi "
               f"ON mi.unit_ref = m.member_ref GROUP BY m.group_ref")
    group_source = lit(_PLAIN_SOURCE_SIG)
    if spec.has_plugin_parts:
        group_source = f"coalesce('part:' || nullif(g._laceleaf_part_sig, ''), {group_source})"
    sigs = (["coalesce(a._member_sig, '')"] if spec.using else []) + ref_sigs
    sig = f"concat_ws('|', {', '.join(sigs)})" if sigs else "''"
    return (f"SELECT g.unit_ref, coalesce(a.waiting, false) AS waiting, "
            f"CASE WHEN coalesce(a.waiting, false) THEN '' ELSE {sig} END AS using_sig, "
            f"{group_source} AS source_sig "
            f"FROM {spec.sel_table} g LEFT JOIN ({agg}) a ON a.group_ref = g.unit_ref {' '.join(ref_joins)}")


def waiting_notice(count: int, spec: RunSpec) -> str:
    """Names each `using` layer as the run declared it: a recipe by its name, not its definition's layer."""
    using = [spec.signed_names.get(u, u) for u in spec.using]
    return f"{count} unit(s) waiting: {', '.join(using)} has no finished, up-to-date result for them yet"


TOOL_CHANGED, SETTINGS_CHANGED, GROUP_CHANGED = "tool changed", "settings changed", "group membership changed"
INPUT_CHANGED, REFERENCE_CHANGED, USING_CHANGED, FORCED = "input changed", "reference changed", "using= input changed", "forced"


def _frozen_status(spec: RunSpec, layer: str) -> str:
    """`status_sql(spec, layer)` materialized once on the pinned connection. The planner reads a layer's status
    twice (the matching prior unit and the latest version of each entity); DuckDB plans the inlined status view
    tree for each read, which dominates planning time once the layer holds rows. The pin's revision is fixed, so
    a table named for the SQL and project holds the same rows for every plan made under it."""
    if f"{layer}_status" not in spec.relations:
        return status_sql(spec, layer)
    sql = status_sql(spec, layer)
    tbl = f"status_{hashlib.md5(f'{spec.project}|{sql}'.encode()).hexdigest()[:16]}"
    name = f"_laceleaf.{tbl}"
    if name not in spec.frozen_statuses:
        con = spec.con
        if con.execute(
            "SELECT 1 FROM duckdb_tables() WHERE schema_name = '_laceleaf' AND table_name = ?",
            [tbl],
        ).fetchone() is None:
            con.execute("CREATE SCHEMA IF NOT EXISTS _laceleaf")
            con.execute(f"CREATE TABLE IF NOT EXISTS {name} AS {sql}")
        spec.frozen_statuses.add(name)
    return f"SELECT * FROM {name}"


def plan_sql(spec: RunSpec) -> str:
    """One row per selected unit, or per call of a selection tool: its action, why one that was run before reruns
    (`rerun`, NULL for a first run or a retry of a unit that only failed), its prior status, and its inputs.

    A call of a selection tool is matched to its group's latest row whatever its membership: a group's identity
    is its key and its membership is its version, so new members rerun the group (`group membership changed`). A unit
    whose source row was edited has a new version; its earlier version gives the reason (`input changed`)."""
    tool, into = spec.tool, spec.into
    assert into is not None
    entity = ENTITY_SQL.format
    n_using = (1 if spec.using else 0) if spec.selection else len(spec.using)

    def tool_changed(a: str) -> str:
        return f"({a}.made_by IS DISTINCT FROM {lit(tool.name)} OR {a}.fn IS DISTINCT FROM {lit(tool.code)})"

    def inputs_changed(a: str) -> str:
        if not spec.keyed_ref_list():
            return lit(USING_CHANGED)
        if not n_using:
            return lit(REFERENCE_CHANGED)
        parts = " OR ".join(f"split_part({a}.using_sig, '|', {i}) IS DISTINCT FROM split_part(s.using_sig, '|', {i})"
                            for i in range(1, n_using + 1))
        return f"CASE WHEN {parts} THEN {lit(USING_CHANGED)} ELSE {lit(REFERENCE_CHANGED)} END"

    def source_sig_changed(a: str) -> str:
        # A status row without a source signature (a stage fallback or a hand-made status view) says nothing
        # about its source, so only a recorded signature can mark the unit's input as changed.
        return f"(coalesce({a}.source_sig, '') <> '' AND {a}.source_sig IS DISTINCT FROM s.source_sig)"

    def why(a: str) -> str:
        return (f"CASE WHEN {tool_changed(a)} THEN {lit(TOOL_CHANGED)} "
                f"WHEN {a}.recipe_sig IS DISTINCT FROM {lit(spec.recipe_sig)} THEN {lit(SETTINGS_CHANGED)} "
                f"WHEN {a}.unit_ref IS DISTINCT FROM s.unit_ref OR {source_sig_changed(a)} "
                f"THEN {lit(GROUP_CHANGED if spec.selection else INPUT_CHANGED)} "
                f"WHEN {a}.run_sig IS DISTINCT FROM {lit(spec.run_sig)} THEN {lit(REFERENCE_CHANGED)} "
                f"WHEN {a}.using_sig IS DISTINCT FROM s.using_sig THEN {inputs_changed(a)} END")

    match = f"{entity('p.unit_ref')} = {entity('s.unit_ref')}" if spec.selection else "p.unit_ref = s.unit_ref"
    status = _frozen_status(spec, into)
    joins, cases = "", []
    if not spec.selection:   # an earlier version of an edited unit, which only gives the reason
        joins += (f"LEFT JOIN (SELECT * FROM ({status}) WHERE live IS NOT NULL "
                  f"QUALIFY row_number() OVER (PARTITION BY {entity('unit_ref')} ORDER BY seq DESC) = 1) e "
                  f"ON {entity('e.unit_ref')} = {entity('s.unit_ref')} ")
        cases.append(f"WHEN e.live IS NOT NULL THEN {why('e')}")
    if spec.previous and (prev := spec.layer(spec.previous)) is not None:
        prev_status = _frozen_status(spec, spec.previous)
        if is_selection_layer(prev) != spec.selection or (
                spec.selection and list(prev.meta.get("group_by") or []) != list(spec.group_by)):
            joins += f"LEFT JOIN (SELECT * FROM ({prev_status}) WHERE live IS NOT NULL ORDER BY seq DESC LIMIT 1) o ON true "
        else:
            on = f"{entity('o.unit_ref')} = {entity('s.unit_ref')}" if spec.selection else "o.unit_ref = s.unit_ref"
            joins += f"LEFT JOIN ({prev_status}) o ON {on} "
        # equal settings and inputs, in a new layer: the upstream layers it reads are others now
        recorded = prev.meta.get("inputs") or {}
        moved = [sig for sig, (using, _) in recorded.items() if list(using) != spec.using]   # type: ignore[union-attr]
        o_why = why("o")
        if moved:
            o_why = f"coalesce({o_why}, CASE WHEN o.run_sig IN ({', '.join(map(lit, moved))}) THEN {lit(USING_CHANGED)} END)"
        cases.append(f"WHEN o.live IS NOT NULL THEN {o_why}")
    first = f"CASE {' '.join(cases)} END" if cases else "NULL"
    if spec.reuse:
        action_sql = (f"CASE WHEN s.waiting THEN 'wait' "
                      f"WHEN p.live IS NULL OR {tool_changed('p')} OR p.recipe_sig IS DISTINCT FROM {lit(spec.recipe_sig)} "
                      f"OR p.stale OR p.run_sig IS DISTINCT FROM {lit(spec.run_sig)} OR p.using_sig IS DISTINCT FROM s.using_sig "
                      f"OR p.unit_ref <> s.unit_ref OR {source_sig_changed('p')} THEN 'run' ELSE 'reuse' END")
        rerun_live = why("p")
    else:
        action_sql = "CASE WHEN s.waiting THEN 'wait' ELSE 'run' END"
        rerun_live = f"coalesce({why('p')}, {lit(FORCED)})"
    latest = status if not spec.selection else (
        f"SELECT * FROM ({status}) QUALIFY row_number() OVER (PARTITION BY {entity('unit_ref')} ORDER BY seq DESC) = 1")
    return f"""
        SELECT s.* EXCLUDE (waiting),
               {action_sql} AS action,
               CASE WHEN s.waiting THEN NULL WHEN p.live IS NULL THEN {first} ELSE {rerun_live} END AS rerun,
               CASE WHEN p.unit_ref IS NOT NULL THEN struct_pack(
                   unit_ref := p.unit_ref, state := p.state, made_by := p.made_by, message := p.message,
                   code := p.code, live := p.live, fn := p.fn, recipe_sig := p.recipe_sig, run_sig := p.run_sig,
                   using_sig := p.using_sig, results_sig := p.results_sig) END AS prior,
               coalesce(p.last_attempt = {lit(UnitState.WAITING)}, false) AS was_waiting
        FROM ({inputs_sql_for(spec)}) s
        LEFT JOIN ({latest}) p ON {match}
        {joins}"""


def _listed(parts: Sequence[str]) -> str:
    return ", ".join(parts[:10]) + (f", and {len(parts) - 10} more" if len(parts) > 10 else "")


def _code_notices(spec: RunSpec, edited: Mapping[str, int]) -> list[str]:
    """Which part of the tool changed since it made the results that rerun (`edited`: their code fingerprint
    -> count), how a pinned tool's code differs from when its pin was recorded, and a warning when an unpinned
    tool reads module state it may change itself."""
    name = spec.tool.name
    entry = spec.layer(spec.into)
    recorded = entry.meta.get("code_parts") if entry is not None else None
    by_parts: dict[tuple[str, ...] | None, int] = {}
    mutable_changed: set[str] = set()
    for fn, n in edited.items():
        prior = recorded.get(fn) if isinstance(recorded, dict) else None
        parts = diff_code_parts(prior, spec.tool.code_parts)
        key = tuple(parts) if parts else None
        by_parts[key] = by_parts.get(key, 0) + n
        if parts:
            prior_mut = set(prior.get("mutable") or ()) if isinstance(prior, dict) else set()
            mutable_changed.update(p for p in parts if p in set(spec.tool.mutable_globals) | prior_mut)
    notices = []
    for key in sorted(by_parts, key=lambda k: (k is None, k or ())):
        n = by_parts[key]
        if key is None:
            notices.append(f"{n} unit(s) rerun: the code of tool {name!r}, or a constant or helper it uses, "
                           f"has changed since it made their results")
        else:
            notices.append(f"{n} unit(s) rerun: tool {name!r} has changed ({_listed(key)}) since it made their results")
    version = spec.tool.version
    held = diff_code_parts(recorded.get(spec.tool.code), spec.tool.code_parts) if isinstance(recorded, dict) else None
    if version is not None and held:
        notices.append(f"tool {name!r} is pinned at version {version} and its code differs from when the pin was "
                       f"recorded ({_listed(held)}): results made before the edit are kept until the version changes")
    warn_mutable = sorted(mutable_changed | set(spec.tool.unhashable_mutable)) if version is None else []
    if warn_mutable:
        notices.append(
            f"warning: tool {name!r} reads mutable module global(s) {', '.join(warn_mutable)}; "
            f"avoid mutating module-level dict/list/set state during execution and pass semantic values "
            f"as tool settings or @laceleaf.tool(version=...)"
        )
    return notices


def count_plan(spec: RunSpec, *, include_run_items: bool = False) -> PlanCounts:
    """Classify planned actions into counts and human notices without mutating anything.

    When `include_run_items` is True, also collect `(unit_ref, using_sig, source_sig)` for every
    `action = 'run'` unit in the same single `plan_sql(spec)` pass.
    """
    run_items_col = (
        ", list(struct_pack(u := CAST(unit_ref AS VARCHAR), "
        "us := CAST(using_sig AS VARCHAR), ss := CAST(source_sig AS VARCHAR))) FILTER (WHERE action = 'run')"
        if include_run_items
        else ""
    )
    rows = spec.con.execute(
        f"SELECT action, rerun, CASE WHEN rerun = {lit(TOOL_CHANGED)} AND prior.made_by = {lit(spec.tool.name)} "
        f"THEN prior.fn END, count(*), count(*) FILTER (WHERE NOT was_waiting), "
        f"count(*) FILTER (WHERE prior IS NOT NULL AND NOT was_waiting){run_items_col} "
        f"FROM ({plan_sql(spec)}) GROUP BY ALL"
    ).fetchall()
    counts: PlanCounts = {
        "run": 0,
        "rerun": {},
        "reuse": 0,
        "wait": 0,
        "newly_waiting": 0,
        "touched_prior": False,
        "notices": [],
        "run_items": [],
        "rerun_by_ref": {},
    }
    edited: dict[str, int] = {}
    for action, rerun, fn, raw_n, raw_fresh, raw_had_prior, *extra in rows:
        n = int(raw_n)
        if action == "wait":
            counts["newly_waiting"] = int(raw_fresh)
            counts["touched_prior"] = int(raw_had_prior) > 0
            counts["notices"].append(waiting_notice(n, spec))
            counts["wait"] += n
        elif action == "run":
            counts["run"] += n
            if rerun is not None:
                counts["rerun"][rerun] = counts["rerun"].get(rerun, 0) + n
            if fn is not None:
                edited[str(fn)] = edited.get(str(fn), 0) + n
            if extra and extra[0]:
                if rerun is not None and spec.scope is not None:
                    counts["rerun_by_ref"].update((str(item["u"]), rerun) for item in extra[0])
                counts["run_items"].extend((str(item["u"]), str(item["us"]), str(item["ss"])) for item in extra[0])
        elif action == "reuse":
            counts["reuse"] += n
    counts["notices"] += _code_notices(spec, edited)
    return counts


# ---- describing the grain --------------------------------------------------------------------------------------

def _count_noun(name: str, count: int) -> str:
    return name[:-1] if count == 1 and name.endswith("s") and not name.endswith("ss") else name


def _n(spec: RunSpec, sql: str) -> int:
    row = spec.one(sql)
    return int(row[0]) if row and row[0] is not None else 0


def _plural(n: int, noun: str) -> str:
    return f"{n} {noun if n == 1 else noun + 's'}"


def _single_home_grain(spec: RunSpec, home: str, sel: str, total: int) -> str:
    kind = spec.kind(home)
    chunks = (
        None if spec.sel_has_tilde is False
        else spec.one(f"SELECT count(*) FILTER (WHERE chunk_parent(unit_ref) IS NOT NULL), "
                      f"count(DISTINCT chunk_parent(unit_ref)) FROM ({sel})")
    )
    regions_info = (
        None if spec.sel_has_caret is False
        else spec.one(f"SELECT count(*) FILTER (WHERE region_parent(unit_ref) IS NOT NULL), "
                      f"count(DISTINCT region_parent(unit_ref)), count(*) FILTER (WHERE contains(unit_ref, '^t.')) "
                      f"FROM ({sel})")
    )
    if chunks and total and chunks[0] == total:
        parents = int(chunks[1])
        noun = _count_noun(home, parents) if kind == "collection" else f"{'row' if parents == 1 else 'rows'} of {home}"
        return f"{_plural(total, 'chunk')} from {parents} {noun}"
    if regions_info and total and regions_info[0] == total:
        parents = int(regions_info[1])
        noun = _count_noun(home, parents) if kind == "collection" else f"{'row' if parents == 1 else 'rows'} of {home}"
        return f"{_plural(total, 'clip' if regions_info[2] == total else 'region')} from {parents} {noun}"
    if kind == "collection":
        unit_kind = _file_unit_kind(spec, home, sel)
        pat = lit(CLIP_UNIT.format(unit_prefix(spec.relations, home).replace(".", "[.]")))
        parent = {"page": "file_ref(unit_ref)", "clip": f"regexp_extract(unit_ref, {pat}, 1)",
                  "plugin unit": "split_part(unit_ref, '@', 1)",
                  "region": "file_ref(unit_ref)"}.get(unit_kind or "")
        if parent is None:
            return f"{total} {_count_noun(home, total)}"
        files = _n(spec, f"SELECT count(DISTINCT {parent}) FROM ({sel})")
        noun = {"page": "page", "clip": "clip", "plugin unit": "unit", "region": "region"}[unit_kind or ""]
        return f"{_plural(total, noun)} from {files} {_count_noun(home, files)}"
    if kind == "layer":
        base = _layer_grain(spec, home, total) or f"{_plural(total, 'row')} from {home}"
    elif kind == "table":
        base = f"{_plural(total, 'row')} from {home}"
    else:
        base = _plural(total, "unit")
    return base


def describe_grain(spec: RunSpec, waiting: int = 0) -> str:
    """Describe the selected input grain in plain words (e.g. '4 pages from 2 filings', '6 filings (1 waiting: page_text)')."""
    if spec.selection and not spec.group_by:   # one call: describe what it takes
        return describe_grain(replace(spec, selection=False, sel_sql=members_sql(spec), sel_table=None), waiting) + ", in one call"
    sel, total = spec.sel_sql, _n(spec, f"SELECT count(*) FROM ({spec.sel_sql})")
    homes = spec.homes
    if spec.group_by:
        src = homes[0] if len(homes) == 1 else (", ".join(homes) or "rows")
        base = f"{total} {'group' if total == 1 else 'groups'} from {spec.group_member_count} {src} (by {', '.join(spec.group_by)})"
    elif len(homes) == 1:
        base = _single_home_grain(spec, homes[0], sel, total)
    elif homes:
        base = f"{_plural(total, 'unit')} across {', '.join(homes)}"
    else:
        base = _plural(total, "unit")
    if waiting > 0 and spec.using:
        return f"{base} ({waiting} waiting: {', '.join(spec.using)})"
    return base


def _layer_grain(spec: RunSpec, home: str, total: int) -> str | None:
    """'N pages from M files' for a layer that holds one row per page of one file collection."""
    desc = spec.relations[home]
    keys = {c.lower() for c, _ in layer_source_keys(desc)}
    cols = {c.lower() for c, _ in desc.schema}
    files = [s for s in (desc.meta.get("sources") or ()) if spec.kind(str(s)) == "collection"]  # type: ignore[union-attr]
    if not (total and len(files) == 1 and "file" in keys and ("page" in keys or "page" in cols)):
        return None
    ref = duckdb_ref(home)
    picked = f"{ref} SEMI JOIN ({spec.sel_sql}) USING (unit_ref)"
    row = spec.one(
        f"SELECT (SELECT count(*) FILTER (WHERE page IS NOT NULL) FROM {picked}), "
        f"(SELECT count(DISTINCT file) FROM {picked}), "
        f"(SELECT count(DISTINCT struct_pack(f := file, p := page)) FILTER (WHERE page IS NOT NULL) FROM {picked}), "
        f"(SELECT count(*) = count(DISTINCT struct_pack(f := file, p := page)) AND count(*) = count(page) FROM {ref})"
    )
    if not row or not row[3] or row[0] != total or row[2] != total:
        return None
    return f"{_plural(total, 'page')} from {row[1]} {_count_noun(str(files[0]), int(row[1]))}"


def close_spec(spec: RunSpec) -> None:
    """Drop the spec's scratch tables, close its read cursor and release its pinned revision."""
    if spec.pin is not None:
        for table in (
            spec.sel_table,
            spec.group_map_table,
            spec.proj_src_table,
            *spec.ref_key_tables,
        ):
            if table:
                spec.con.execute(f"DROP TABLE IF EXISTS {table}")
    if spec.source is not None:
        spec.source.close()
    spec.sel_table = spec.group_map_table = spec.proj_src_table = None
    spec.ref_key_tables.clear()
    spec.sel_has_tilde = None
    spec.sel_has_caret = None
    spec.frozen_statuses.clear()
    if spec.pin is not None:
        spec.pin.close()
        spec.pin = None
