"""A handle on one project. Its recipes are short names here (`housing.sql("SELECT * FROM names")`,
`housing.refresh("names")`), and `<project path>.<name>` (`"alice.housing.names"`) in `b[...]`, `b.plan()` and
`b.refresh()`.

To compare two projects, name their Relations for one query: `b.sql("SELECT ... FROM a JOIN z ...",
tables={"a": alice["names"], "z": bob["names"]})`, or `alice.sql(..., tables={"z": bob["names"]})`.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

from ..core.spec import ReferenceSpec, ToolTarget
from . import recipes

if TYPE_CHECKING:
    from ..bucket import Bucket
    from ..relation import Relation
    from .refresh import RefreshPlan
    from .run import RunProgress


class Project:
    """A named child project inside a bucket. Most apps need only `laceleaf.open`; see help(laceleaf)."""

    def __init__(self, bucket: Bucket, schema: str) -> None:
        self.bucket = bucket
        self.schema = schema   # the DuckDB schema: `alice__housing` for alice's housing

    @property
    def name(self) -> str:
        """The project's path: `alice.housing` for alice's child project housing."""
        return recipes.public(self.schema)

    def __repr__(self) -> str:
        return f"Project({self.name!r})"

    @property
    def parent(self) -> Project | None:
        parent = recipes.parent(self.schema)
        return None if parent is None else Project(self.bucket, parent)

    def project(self, name: str, *, files: str | None | recipes.Unchanged = recipes.UNCHANGED) -> Project:
        """The child project `name`, made the first time it is asked for.

        files: a SELECT returning the file paths in this project; the project's recipes run only over those
        files (and only over files this project's ancestors have too). Left out, the project opens as it is;
        None clears its files, so it reads every file this project does.
        """
        return self.bucket.project(name, parent=self, files=files)

    def define(self, name: str, tool: ToolTarget, *, over: str | Relation, where: str | None = None,
               using: str | Sequence[str] = (), reference: ReferenceSpec = (),
               batch: int | None = None, parallel: int | None = None,
               group_by: str | Sequence[str] | None = None) -> str:
        """Declare recipe `name` here; returns its target, `"<project path>.<name>"`. See `Bucket.define()`."""
        return self.bucket._define(self.schema, name, tool, over=over, where=where, using=using, reference=reference,
                                   batch=batch, parallel=parallel, group_by=group_by)

    def default(self, name: str) -> str:
        """The shared layer `name` stands for here now: this project's binding, else its nearest ancestor's.
        A pure read: nothing is pinned or written."""
        with recipes.reading(self.bucket) as ctx:
            return recipes.layer(ctx, self.schema, name)

    def sql(self, query: str, params: Sequence[Any] | Mapping[str, Any] | None = None,
            tables: Mapping[str, Relation] | None = None) -> Relation:
        """One read-only SELECT in which a name means this project's recipe, else an ancestor's, else a bucket
        relation. The Relation keeps this project's names until it runs. `tables` names other Relations for
        this query only: `housing.sql("SELECT ... FROM names JOIN bob_names ...", tables={"bob_names":
        bob_housing["names"]})`."""
        return self.bucket._project_sql(self.schema, query, params, tables)

    def _targets(self, names: Sequence[str]) -> list[str]:
        with recipes.reading(self.bucket) as ctx:
            chosen = list(names) or recipes.visible(ctx, self.schema)
        return [f"{self.name}.{n}" for n in chosen]

    def plan(self, *names: str, reuse: bool = True) -> RefreshPlan:
        """`b.plan()` for recipes of this project by short name; none named is every recipe it has."""
        from .refresh import RefreshPlan, check_reuse

        check_reuse(reuse, names)
        targets = self._targets(names)
        return self.bucket.plan(*targets, reuse=reuse) if targets else RefreshPlan()

    def refresh(
        self,
        *names: str,
        strict: bool = False,
        reuse: bool = True,
        on_progress: Callable[[RunProgress], Any] | None = None,
    ) -> dict[str, Relation]:
        """`b.refresh()` for recipes of this project by short name; none named is every recipe it has."""
        from .calls import _check_on_progress
        from .refresh import check_reuse

        self.bucket.writable()
        check_reuse(reuse, names)
        _check_on_progress(on_progress)
        targets = self._targets(names)
        return self.bucket.refresh(*targets, strict=strict, reuse=reuse, on_progress=on_progress) if targets else {}

    def status(self) -> Relation:
        """`(layer, unit_ref, state, message, code, ran_at, group_keys)` for each refreshed recipe this project has, by short name."""
        return self.bucket._project_status(self.schema)

    def __getitem__(self, name: str) -> Relation:
        return self.bucket[f"{self.name}.{name}"]
