"""The free plan, refresh, and status of recipes, built on the direct `run()` and `plan()`.

`plan()` calls no tool and writes nothing: each stage is planned by the direct `plan()` over the rows it would run
over, and a stage that reads one with work to do (or one not computed yet) is `pending <upstream>`, however many
hops away. `refresh()` pins what each stage reads, then runs each stage over its project's current selection,
upstream first, so a target brings up only what it needs. A stage shows the layer it ran, failed units aside; a
redefined stage keeps its last settled layer until a run of the new one settles every unit. The layers replaced definitions left behind are dropped once no binding stands
for them.
"""
from __future__ import annotations

import dataclasses
from collections import Counter
from collections.abc import Callable, Sequence
from time import monotonic
from typing import TYPE_CHECKING, Any

from ..core.engine import duckdb_ref, public_kind
from ..core.spec import is_paid
from ..errors import LaceleafError, Stop
from ..schema import UnitState, lit, q
from ..storage.catalog import RelationDescriptor, Transaction
from ..storage.handles import _set_meta
from ..storage.refs import ENTITY_SQL
from ..storage.status_sql import not_removed_sql, unit_state_sql
from . import recipe_tools, recipes
from . import run as runs
from .plan import Plan
from .status import per_unit_current_sql

if TYPE_CHECKING:
    from ..bucket import Bucket
    from ..core.spec import ToolTarget
    from ..relation import Relation


@dataclasses.dataclass(frozen=True)
class RecipePlan:
    """One recipe's plan: what its run would do, or the upstream it waits for, or its missing tool."""

    name: str
    layer: str
    plan: Plan | None = None
    pending: str | None = None
    needs_tool: bool = False
    paid: bool = False

    @property
    def state(self) -> str:
        return "needs_tool" if self.needs_tool else "pending" if self.pending else "planned"

    # A pending stage's counts depend on what its upstream run produces, and a stage that needs its tool cannot
    # be planned: both are None, not 0.
    @property
    def to_run(self) -> int | None:
        return self.plan.to_run if self.plan else None

    @property
    def paid_calls(self) -> int | None:
        return self.plan.paid_calls if self.plan else None

    @property
    def rerun(self) -> dict[str, int] | None:
        return self.plan.rerun if self.plan else None

    @property
    def reused(self) -> int | None:
        return self.plan.reused if self.plan else None

    @property
    def to_remove(self) -> int | None:
        return self.plan.to_remove if self.plan else None

    def to_dict(self) -> dict[str, Any]:
        """Plain JSON dict for this recipe stage's plan."""
        return {
            "name": self.name,
            "layer": self.layer,
            "state": self.state,
            "pending": self.pending,
            "needs_tool": self.needs_tool,
            "paid": self.paid,
            "paid_calls": self.paid_calls,
            "to_run": self.to_run,
            "rerun": dict(self.rerun) if self.rerun is not None else None,
            "reused": self.reused,
            "waiting": self.plan.waiting if self.plan is not None else None,
            "to_remove": self.to_remove,
            "reused_from_preview": self.plan.reused_from_preview if self.plan is not None else None,
            "grain": self.plan.grain if self.plan is not None else "",
            "batch": self.plan.batch if self.plan is not None else None,
            "notices": list(self.plan.notices) if self.plan is not None else [],
            "plan": self.plan.to_dict() if self.plan is not None else None,
        }

    def __str__(self) -> str:
        if self.needs_tool:
            return f"{self.name}: needs_tool (define it in this process)"
        if self.pending:
            return f"{self.name}: pending {self.pending}" + (" (paid)" if self.paid else "")
        assert self.plan is not None
        return f"{self.name}: {str(self.plan).partition(': ')[2]}"


class RefreshPlan(dict[str, RecipePlan]):
    """A plan per recipe, upstream first, keyed by recipe name."""

    def layers(self) -> set[str]:
        return {stage.layer for stage in self.values()}

    @property
    def paid_calls(self) -> int | None:
        if any(stage.needs_tool or (stage.paid and stage.paid_calls is None) for stage in self.values()):
            return None
        return sum(stage.paid_calls or 0 for stage in self.values())

    def to_dict(self) -> dict[str, Any]:
        """Plain JSON-serializable dict describing the refresh plan, plus per-stage `stages`."""
        rerun: dict[str, int] = {}
        notices: list[str] = []
        to_run = 0
        reused = 0
        waiting = 0
        to_remove = 0
        reused_from_preview = 0
        paid = False
        pending: list[str] = []
        needs_tool: list[str] = []
        for stage in self.values():
            paid = paid or stage.paid
            if stage.needs_tool:
                needs_tool.append(stage.name)
                notices.append(f"{stage.name}: needs_tool (define it in this process)")
            elif stage.pending:
                pending.append(stage.name)
                notices.append(f"{stage.name}: pending {stage.pending}" + (" (paid)" if stage.paid else ""))
            if stage.plan is not None:
                to_run += stage.plan.to_run
                for why, count in stage.plan.rerun.items():
                    rerun[why] = rerun.get(why, 0) + count
                reused += stage.plan.reused
                waiting += stage.plan.waiting
                to_remove += stage.plan.to_remove
                reused_from_preview += stage.plan.reused_from_preview
                notices.extend(f"{stage.name}: {n}" for n in stage.plan.notices)
        names = list(self.keys())
        only = next(iter(self.values())) if len(self) == 1 else None
        grain = only.plan.grain if only is not None and only.plan is not None else ""
        return {
            "layer": ", ".join(names) if names else None,
            "grain": grain,
            "to_run": to_run,
            "rerun": rerun,
            "reused": reused,
            "waiting": waiting,
            "to_remove": to_remove,
            "reused_from_preview": reused_from_preview,
            "paid": paid,
            "paid_calls": self.paid_calls,
            "notices": notices,
            "pending": pending,
            "needs_tool": needs_tool,
            "stages": {name: stage.to_dict() for name, stage in self.items()},
        }

    def __str__(self) -> str:
        return "\n".join(map(str, self.values())) or "(no recipes)"


def stages(ctx: recipes.Ctx, targets: Sequence[str]) -> list[tuple[str, str]]:
    pairs = [recipes.parse_target(ctx, t) for t in targets] if targets else recipes.own(ctx)
    return recipes.order(ctx, pairs)


def _tool(bucket: Bucket, ctx: recipes.Ctx, ns: str, name: str) -> ToolTarget | None:
    rid = str(recipes.resolve(ctx, ns, name))
    return recipe_tools.tool_for(bucket, rid, ctx.recipes[rid])


def _check_scoped_recipe_refs(ctx: recipes.Ctx, ns: str, tool: ToolTarget) -> None:
    """Refuse a recipe handle bound as a whole-recipe reference once `ns` (or an ancestor) has a `files=` scope."""
    from ..core.spec import ConfiguredTool
    from ..relation import _scoped_recipe_ref_error

    if recipes.project_files(ctx, ns) and isinstance(tool, ConfiguredTool) and tool.recipe_ref_handles:
        raise _scoped_recipe_ref_error(ns, tool.recipe_ref_handles[0])


def check_reuse(reuse: object, targets: Sequence[object]) -> None:
    if type(reuse) is not bool:
        raise LaceleafError("invalid_argument", "reuse must be boolean")
    if not reuse and not targets:
        raise LaceleafError("invalid_argument",
                         "reuse=False requires at least one named target so upstream recipes are not accidentally rerun")


def _run_args(ctx: recipes.Ctx, ns: str, name: str, *, reuse: bool) -> dict[str, Any]:
    """The direct run()/plan() keywords of a stage: its layer, the rows it runs over, and its inputs by layer."""
    rec = ctx.recipes[str(recipes.resolve(ctx, ns, name))]
    ref_names, ref_keys = recipes.reference_spec(rec)

    def made(u: str) -> str:
        return recipes.layer(ctx, ns, u) if recipes.resolve(ctx, ns, u) is not None else u

    into = recipes.layer(ctx, ns, name)
    # an upstream recipe's layer is named for its definition; the stage reads it by the recipe's name, so a
    # redefined upstream reads as changed inputs, not changed settings
    signed = {made(u): u for u in [*rec["using"], *ref_names] if recipes.resolve(ctx, ns, u) is not None}
    # the layer this stage's previous declaration published: units it holds that run here are reruns
    shown = recipes.shown(ctx, ns, name)
    return {"over": recipes.selection(ctx, ns, name), "into": into,
            "using": [made(u) for u in rec["using"]], "reference": {made(n): ref_keys.get(n) for n in ref_names},
            "batch": rec.get("batch"), "parallel": recipes.parallel_for(ctx, ns, name),
            "group_by": tuple(rec.get("group_by") or ()), "reuse": reuse, "signed_names": signed,
            "previous": shown if shown is not None and shown != into else None,
            "recipe": recipes.target(ns, name), **_scope_kwargs(ctx, ns, name)}


def _stage_tool(bucket: Bucket, tool: ToolTarget, args: dict[str, Any], **extra: Any) -> tuple[Any, Any]:
    """Resolve a stage's tool with its recipe-only run options (declared input names, previous layer)."""
    from ..relation import _resolve_tool

    return _resolve_tool(bucket, tool, **args, **extra)


def _scope_kwargs(ctx: recipes.Ctx, ns: str, name: str) -> dict[str, Any]:
    """The direct run()/plan() keywords that tell the runner which units of a shared layer this project owns."""
    return {"scope": (f"ns:{ns}", None)}


def plan(bucket: Bucket, targets: Sequence[str], *, reuse: bool = True) -> RefreshPlan:
    check_reuse(reuse, targets)
    report = RefreshPlan()
    with recipes.reading(bucket) as ctx:
        explicit = {recipes.parse_target(ctx, t) for t in targets} if not reuse else set()
        dirty: dict[str, str] = {}   # layers with work to do -> the stage that has it
        planned: set[tuple[str, tuple[str, ...]]] = set()
        scheduled: dict[str, set[str]] = {}
        for ns, name in stages(ctx, targets):
            made = recipes.layer(ctx, ns, name)
            stage_reuse = (ns, name) not in explicit
            stage_key = (made, tuple(recipes.project_files(ctx, ns)))
            if stage_reuse and stage_key in planned:   # same layer and same file selection: one stage
                continue
            planned.add(stage_key)
            label = recipes.label(ctx, ns, name)
            if label in report:
                label = recipes.target(ns, name)
            ups = list(dict.fromkeys(
                recipes.layer(ctx, home, d)
                for home, d in recipes.deps(ctx, ns, str(recipes.resolve(ctx, ns, name)))
            ))
            upstream = next((dirty[u] for u in ups if u in dirty), next((u for u in ups if u not in ctx.relations), None))
            tool = _tool(bucket, ctx, ns, name)
            if tool is None:
                report[label] = RecipePlan(label, made, needs_tool=True)
            elif upstream is not None:
                _check_scoped_recipe_refs(ctx, ns, tool)
                report[label] = RecipePlan(label, made, pending=upstream, paid=is_paid(tool))
            else:
                _check_scoped_recipe_refs(ctx, ns, tool)
                stage = runs.plan(bucket, *_stage_tool(bucket, tool, _run_args(ctx, ns, name, reuse=stage_reuse)))
                assert isinstance(stage, Plan)
                done = scheduled.setdefault(made, set())
                shared = min(len(stage.run_refs & done), stage.to_run) if stage_reuse else 0
                remaining = stage.run_refs - done
                done |= stage.run_refs
                if shared:
                    new_to_run = stage.to_run - shared
                    stage = dataclasses.replace(
                        stage,
                        to_run=new_to_run,
                        rerun=dict(Counter(why for ref, why in stage.rerun_by_ref.items() if ref in remaining)),
                        reused=stage.reused + shared,
                    )
                report[label] = RecipePlan(label, made, plan=stage, paid=stage.paid)
                if not (stage.run_refs or stage.to_run or stage.waiting or stage.to_remove) and made in ctx.relations:
                    continue
            dirty[made] = label
    return report


class _StageProgress:
    """Forwards per-stage `RunProgress` with the public stage name and truthful `committed` visibility."""

    def __init__(
        self,
        bucket: Bucket,
        ns: str,
        name: str,
        stage_target: str,
        stage_into: str,
        *,
        initial_publish: bool,
        deferred_publish: bool,
        on_progress: Callable[[runs.RunProgress], Any],
    ) -> None:
        self._bucket = bucket
        self._ns = ns
        self._name = name
        self._stage_target = stage_target
        self._stage_into = stage_into
        self._pending_publish = initial_publish
        self._deferred_publish = deferred_publish
        self._on_progress = on_progress
        self._started_at = monotonic()
        self._last_progress: runs.RunProgress | None = None
        self._last_emitted: tuple[int, bool] | None = None
        self._stopped = False

    @property
    def stopped(self) -> bool:
        return self._stopped

    def __call__(self, progress: runs.RunProgress) -> Any:
        if self._deferred_publish:
            # Redefined stages keep serving the previous settled layer until this run settles and publishes.
            # Never emit `committed=True` before the public stage view switches to `self._stage_into`.
            staged = dataclasses.replace(progress, layer=self._stage_target, committed=False)
            self._last_progress = staged
            # Defer a zero-work final snapshot until post-publish determines whether the public view switched.
            if progress.committed and progress.done == 0 and progress.total == 0:
                return None
            key = (staged.done, False)
            if self._last_emitted == key:
                return None
            self._last_emitted = key
            try:
                return self._on_progress(staged)
            except Stop:
                self._stopped = True
                raise
        committed = progress.committed
        if committed and self._pending_publish:
            with recipes.writing(self._bucket) as (ctx, tx):
                current_pub = ctx.published.get(self._ns, {}).get(self._name)
                if self._stage_into in ctx.relations and (current_pub is None or current_pub not in ctx.relations):
                    recipes.publish(ctx, tx, self._ns, self._name, self._stage_into)
                    self._pending_publish = False
            if self._pending_publish:
                committed = False
        key = (progress.done, committed)
        if self._last_emitted == key:
            return None
        self._last_emitted = key
        try:
            return self._on_progress(dataclasses.replace(progress, layer=self._stage_target, committed=committed))
        except Stop:
            self._stopped = True
            raise

    def finish(self, summary: Any, *, published: bool) -> None:
        if not self._deferred_publish or self._stopped or self._last_progress is None:
            return
        if published:
            final = dataclasses.replace(
                self._last_progress,
                committed=True,
                elapsed_s=max(self._last_progress.elapsed_s, monotonic() - self._started_at),
            )
            key = (final.done, True)
            if self._last_emitted == key:
                return
            self._last_emitted = key
        elif self._last_emitted is None:
            final = dataclasses.replace(
                self._last_progress,
                committed=False,
                elapsed_s=max(self._last_progress.elapsed_s, monotonic() - self._started_at),
            )
            self._last_emitted = (final.done, False)
        else:
            return
        try:
            self._on_progress(final)
        except Stop as stop:
            self._stopped = True
            notices = getattr(summary, "notices", None)
            if isinstance(notices, list):
                notices.append(f"stopped by on_progress: {stop}")


def _run_stage(
    bucket: Bucket,
    ns: str,
    name: str,
    tool: ToolTarget,
    *,
    strict: bool,
    reuse: bool,
    on_progress: Callable[[runs.RunProgress], Any] | None,
) -> tuple[Any, bool]:
    with recipes.reading(bucket) as ctx:
        args = _run_args(ctx, ns, name, reuse=reuse)
        shown = recipes.shown(ctx, ns, name)
    stage_progress = (
        _StageProgress(
            bucket,
            ns,
            name,
            recipes.target(ns, name),
            args["into"],
            initial_publish=shown is None,
            deferred_publish=shown is not None and shown != args["into"],
            on_progress=on_progress,
        )
        if on_progress is not None
        else None
    )
    try:
        fn_arg, opts_arg = _stage_tool(bucket, tool, args, strict=strict)
        summary = (
            runs.run(bucket, fn_arg, opts_arg, on_progress=stage_progress)
            if stage_progress is not None
            else runs.run(bucket, fn_arg, opts_arg)
        )
    except BaseException as err:
        try:
            with recipes.writing(bucket) as (ctx, tx):
                if args["into"] in ctx.relations:
                    _mark(ctx, tx, args["into"])
                    if recipes.shown(ctx, ns, name) in (None, args["into"]):
                        recipes.publish(ctx, tx, ns, name, args["into"])
        except Exception as publish_err:
            raise err from publish_err
        raise
    stopped = stage_progress is not None and stage_progress.stopped
    settled = not (getattr(summary, "failed", 0) or getattr(summary, "waiting", 0) or stopped)
    published = False
    with recipes.writing(bucket) as (ctx, tx):
        _mark(ctx, tx, args["into"])
        recipes.record_run(ctx, ns, name, args["into"], getattr(summary, "failed", 0), getattr(summary, "waiting", 0))
        # shown before a stage that reads its view runs; a run that left units failed or waiting is shown too,
        # unless the stage shows an earlier definition's settled layer, which it keeps until a run settles
        if settled or recipes.shown(ctx, ns, name) in (None, args["into"]):
            recipes.publish(ctx, tx, ns, name, args["into"])
            published = True
    if stage_progress is not None:
        stage_progress.finish(summary, published=published)
        stopped = stage_progress.stopped
    return summary, stopped


def refresh(
    bucket: Bucket,
    targets: Sequence[str],
    *,
    strict: bool = False,
    reuse: bool = True,
    on_progress: Callable[[runs.RunProgress], Any] | None = None,
) -> dict[str, Relation]:
    """Run the stale part of each target and of what it reads, upstream first; each relation returned carries
    its stage's run summary. A missing tool stops the refresh before any tool runs. With `strict`, a stage runs
    as `run(strict=True)` does, raising at its first failed unit, and a stage that leaves units waiting raises
    too; either way no later stage runs, and what finished is saved. With `reuse=False`, explicitly named
    targets rerun all ready units while upstream dependencies keep reusing saved results."""
    check_reuse(reuse, targets)
    runs._check_on_progress(on_progress)
    with recipes.reading(bucket) as ctx:
        explicit = {recipes.parse_target(ctx, t) for t in targets} if not reuse else set()
        order = stages(ctx, targets)
        tools = {(ns, name): _tool(bucket, ctx, ns, name) for ns, name in order}
        missing = [recipes.label(ctx, ns, name) for (ns, name), tool in tools.items() if tool is None]
        if missing:
            raise LaceleafError("needs_tool", f"define {', '.join(missing)} in this process before refreshing; nothing ran")
        for (ns, _), tool in tools.items():
            _check_scoped_recipe_refs(ctx, ns, tool)  # type: ignore[arg-type]
    with recipes.writing(bucket) as (ctx, _):
        recipes.pin(ctx, order)
    summaries: dict[tuple[str, str], Any] = {}
    for ns, name in order:
        summary, stopped = _run_stage(
            bucket,
            ns,
            name,
            tools[ns, name],  # type: ignore[arg-type]
            strict=strict,
            reuse=(ns, name) not in explicit,
            on_progress=on_progress,
        )
        summaries[ns, name] = summary
        if stopped:
            break
        if strict and getattr(summary, "waiting", 0):
            raise LaceleafError("waiting", f"{recipes.target(ns, name)}: {summary.waiting} unit(s) waiting for "
                             "their inputs; no later recipe ran")
    with recipes.writing(bucket) as (ctx, tx):
        recipes.drop_layers(ctx, tx, recipes.stale_layers(ctx))
    out: dict[str, Relation] = {}
    for ns, name in order:
        if (ns, name) not in summaries:
            continue
        # keyed and named as b.status() names the stage: inherited siblings are each their own stage here
        here = recipes.target(ns, name)
        rel = out[here] = bucket[here]
        summary = summaries[ns, name]
        named = dataclasses.is_dataclass(summary) and any(f.name == "layer" for f in dataclasses.fields(summary))
        _set_meta(rel).summary = dataclasses.replace(summary, layer=here) if named else summary
    return out


def _mark(ctx: recipes.Ctx, tx: Transaction, made: str) -> None:
    """Keep a recipe's layer out of the bucket's names: the stage views show it."""
    found = ctx.relations.get(made)
    if found is not None and not found.meta.get("recipe_layer"):
        tx.set_relation(dataclasses.replace(found, meta={**found.meta, "internal": True, "recipe_layer": True}))
        ctx.reload()
        ctx.touched = True


_EMPTY = ("SELECT NULL::VARCHAR AS layer, NULL::VARCHAR AS unit_ref, NULL::VARCHAR AS state, NULL::VARCHAR AS message, "
          "NULL::VARCHAR AS code, NULL::TIMESTAMPTZ AS ran_at, NULL::JSON AS group_keys WHERE false")


def _group_keys_sql(
    desc: RelationDescriptor | None,
    status_desc: RelationDescriptor | None,
    alias: str,
) -> str:
    if status_desc is None:
        return "NULL::JSON"
    keys = list(status_desc.meta.get("group_keys") or ())
    if not keys and desc is not None and status_desc.meta.get("status_for") == desc.name:
        keys = list(desc.meta.get("group_by") or ())
    if not keys or len(status_desc.schema) < len(keys):
        return "NULL::JSON"
    cols = [col for col, _ in status_desc.schema[-len(keys) :]]
    args = ", ".join(f"{lit(key)}, {alias}.{q(col)}" for key, col in zip(keys, cols, strict=True))
    return f"json_object({args})"


def _layer_status_select(
    ctx: recipes.Ctx,
    desc: RelationDescriptor | None,
    status_view: str,
    shown_as: str,
    *,
    errors_only: bool,
) -> str:
    sref = duckdb_ref(status_view)
    status_desc = ctx.relations.get(status_view)
    group_keys_expr = _group_keys_sql(desc, status_desc, "s")
    has_live = status_desc is not None and any(c == "live" for c, _ in status_desc.schema)
    has_seq = status_desc is not None and any(c == "seq" for c, _ in status_desc.schema)
    seq_order = ", s.seq DESC" if has_seq else ""
    if desc is not None and desc.meta.get("selection"):
        order_by = "s.seq DESC" if has_seq else "s.unit_ref"
        ranked = (
            f"SELECT {lit(shown_as)} AS layer, s.unit_ref, s.state, s.message, s.code, s.ran_at, "
            f"{group_keys_expr} AS group_keys, s.last_attempt "
            f"FROM {sref} s "
            f"QUALIFY row_number() OVER (PARTITION BY {ENTITY_SQL.format('s.unit_ref')} ORDER BY {order_by}) = 1"
        )
        conds = [not_removed_sql("r")]
        if errors_only:
            conds.append(f"r.last_attempt = {lit(UnitState.FAILED)}")
        return (
            f"SELECT layer, unit_ref, state, message, code, ran_at, group_keys FROM ({ranked}) r WHERE "
            + " AND ".join(conds)
        )
    where = f" WHERE s.last_attempt = {lit(UnitState.FAILED)}" if errors_only else ""
    runner_status = ctx.relations.get(f"{desc.name}_status") if desc is not None else None
    already_current = bool(
        (status_desc is not None and status_desc.meta.get("current_projected"))
        or (runner_status is not None and runner_status.meta.get("current_projected"))
    )
    current = None
    if not already_current and has_live and desc is not None and desc.policy == "derived":
        raw_sources = desc.meta.get("sources")
        sources = [str(s) for s in (raw_sources if isinstance(raw_sources, list) else desc.dependencies) if str(s) in ctx.relations]
        if sources:
            current = per_unit_current_sql(ctx.relations, sources, sref, unit_ref_col="unit_ref")
    if current is None:
        return (
            f"SELECT {lit(shown_as)}, s.unit_ref, s.state, s.message, s.code, s.ran_at, {group_keys_expr} "
            f"FROM {sref} s{where}"
        )
    ranked = (
        f"SELECT {lit(shown_as)} AS layer, cur.unit_ref, "
        f"{unit_state_sql('s', stale_sql='s.unit_ref <> cur.unit_ref')} AS state, "
        f"s.message, s.code, s.ran_at, {group_keys_expr} AS group_keys, s.last_attempt "
        f"FROM {sref} s "
        f"JOIN ({current}) cur ON {ENTITY_SQL.format('s.unit_ref')} = {ENTITY_SQL.format('cur.unit_ref')} "
        f"QUALIFY row_number() OVER (PARTITION BY cur.unit_ref ORDER BY (s.unit_ref = cur.unit_ref) DESC{seq_order}) = 1"
    )
    return f"SELECT layer, unit_ref, state, message, code, ran_at, group_keys FROM ({ranked}) r" + (
        f" WHERE r.last_attempt = {lit(UnitState.FAILED)}" if errors_only else ""
    )


def status_sql(bucket: Bucket, *, errors_only: bool = False, schema: str | None = None) -> str:
    """`(layer, unit_ref, state, message, code, ran_at, group_keys)`: with `schema`, for each refreshed recipe
    that project sees, by short name; else for each current file, each ordinary layer, and each stage a project
    binds. Layers an old definition left behind are not listed."""
    parts = [_EMPTY]
    with recipes.reading(bucket) as ctx:
        if schema is not None:
            named = [(schema, name, name) for name in recipes.visible(ctx, schema)]
        else:
            named = [(ns, name, recipes.target(ns, name)) for ns, name in recipes.own(ctx)]
            for n, d in sorted(ctx.relations.items()):
                if public_kind(d) == "collection" and not d.meta.get("made_for"):
                    parts.append(
                        f"SELECT {lit(n)}, unit_ref, CASE WHEN error IS NULL THEN {lit(UnitState.DONE)} ELSE {lit(UnitState.FAILED)} END, error, "
                        f"code, added_at, NULL::JSON FROM {duckdb_ref(n)}"
                        + (" WHERE error IS NOT NULL" if errors_only else ""))
                elif public_kind(d) == "layer" and d.policy == "derived" and n + "_status" in ctx.relations:
                    parts.append(_layer_status_select(ctx, d, n + "_status", n, errors_only=errors_only))
        for ns, name, shown_as in named:
            view = recipes.target(ns, name) + "_status"
            if (reason := recipes.broken(ctx, ns, name)) is not None:   # its view still serves the last rows
                parts.append(f"SELECT {lit(shown_as)}, NULL, {lit(UnitState.FAILED)}, {lit(reason)}, 'invalid_sql', NULL::TIMESTAMPTZ, NULL::JSON")
            elif view in ctx.relations:
                made = recipes.shown(ctx, ns, name)
                made_desc = ctx.relations.get(made) if made is not None else None
                parts.append(_layer_status_select(ctx, made_desc, view, shown_as, errors_only=errors_only))
    return " UNION ALL ".join(parts)
