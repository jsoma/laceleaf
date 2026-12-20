"""Local catalog boundary.

Read and write contexts present coherent catalog revisions. Data parts are immutable.
The common relation reader interprets the descriptors and resolves citations.
"""
from __future__ import annotations

import copy
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal, NoReturn, Protocol

type JsonValue = None | bool | int | float | str | list[JsonValue] | dict[str, JsonValue]


class StoredMeta(Mapping[str, JsonValue]):
    """An immutable catalog mapping with lazily decoded values."""

    def __deepcopy__(self, memo: dict[int, Any]) -> dict[str, Any]:
        return copy.deepcopy(dict(self), memo)


class FrozenDict(dict[str, Any]):
    """Read-only dict subclass: JSON-serializable, dict-compatible, raises TypeError on mutation."""

    __slots__ = ()

    def _read_only(self, *_args: Any, **_kwargs: Any) -> NoReturn:
        raise TypeError("'FrozenDict' object does not support item assignment or mutation")

    __setitem__ = _read_only
    __delitem__ = _read_only
    pop = _read_only
    popitem = _read_only
    clear = _read_only
    update = _read_only
    setdefault = _read_only
    __ior__ = _read_only

    def __copy__(self) -> dict[str, Any]:
        return dict(self)

    def __deepcopy__(self, memo: dict[int, Any]) -> dict[str, Any]:
        return {copy.deepcopy(k, memo): copy.deepcopy(v, memo) for k, v in self.items()}


class FrozenList(list[Any]):
    """Read-only list subclass: JSON-serializable, list-compatible, raises TypeError on mutation."""

    __slots__ = ()

    def _read_only(self, *_args: Any, **_kwargs: Any) -> NoReturn:
        raise TypeError("'FrozenList' object does not support item assignment or mutation")

    __setitem__ = _read_only
    __delitem__ = _read_only
    append = _read_only
    extend = _read_only
    insert = _read_only
    pop = _read_only
    remove = _read_only
    clear = _read_only
    reverse = _read_only
    sort = _read_only
    __iadd__ = _read_only
    __imul__ = _read_only

    def __copy__(self) -> list[Any]:
        return list(self)

    def __deepcopy__(self, memo: dict[int, Any]) -> list[Any]:
        return [copy.deepcopy(v, memo) for v in self]


_EMPTY_FROZEN_DICT: FrozenDict = FrozenDict()
_IMMUTABLE_JSON_TYPES = (str, int, float, bool, type(None), FrozenDict, FrozenList)


def freeze_json(value: Any) -> Any:
    """Recursively freeze dicts/Mappings into `FrozenDict` and lists/tuples into `FrozenList`."""
    t = type(value)
    if t in _IMMUTABLE_JSON_TYPES:
        return value
    if t is dict or isinstance(value, Mapping):
        return FrozenDict((k, freeze_json(v)) for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return FrozenList(freeze_json(v) for v in value)
    return value


@dataclass(frozen=True)
class SnapshotInfo:
    name: str
    revision: int
    created: datetime
    id: str


def _empty_frozen_dict() -> FrozenDict:
    return _EMPTY_FROZEN_DICT


@dataclass(frozen=True)
class RelationDescriptor:
    name: str
    schema: tuple[tuple[str, str], ...]
    policy: Literal["files", "keyed", "derived", "view"]
    parts: tuple[str, ...]
    dependencies: tuple[str, ...] = ()
    keys: tuple[str, ...] = ()
    cite_columns: tuple[str, ...] = ()
    meta: Mapping[str, JsonValue] = field(default_factory=_empty_frozen_dict)

    def __post_init__(self) -> None:
        if not isinstance(self.meta, (FrozenDict, StoredMeta)):
            object.__setattr__(self, "meta", freeze_json(self.meta))


class Revision(Protocol):
    @property
    def revision(self) -> int: ...

    @property
    def relations(self) -> Mapping[str, RelationDescriptor]: ...


class Transaction(Revision, Protocol):
    def set_relation(self, descriptor: RelationDescriptor) -> None: ...
    def drop_relation(self, name: str) -> None: ...
    def allocate_ids(self, counter: str, count: int) -> range:
        """Reserve consecutive positive IDs. Committed reservations survive restore."""
        ...

    def snapshot(self, name: str) -> None: ...
    def restore(self, name: str) -> None: ...
    def drop_snapshot(self, name: str) -> None: ...


class Catalog(Protocol):
    def read(self, snapshot: str | None = None, *, expected_id: str | None = None) -> AbstractContextManager[Revision]:
        """Keep this revision's parts readable until the caller exits."""
        ...

    def list_snapshots(self) -> list[SnapshotInfo]:
        """Return all named snapshots sorted oldest-first by `(created, name)`."""
        ...

    def write(self) -> AbstractContextManager[Transaction]:
        """Start from current state, serialize the edit, commit on success and abort on error."""
        ...

    def counter_top(self, counter: str) -> int:
        """Tentative high-water mark. Confirm with allocate_ids before publishing."""
        ...

    def head_revision(self) -> int:
        """Return the current committed catalog revision number."""
        ...

    def worker_lock(
        self,
        timeout: float | None = None,
        *,
        layer: str | None = None,
    ) -> AbstractContextManager[None]:
        """Exclude another worker (whole-bucket when `layer is None`, per-layer when `layer` is set);
        allow reporter writes. Process death releases the lock."""
        ...

    def is_whole_bucket_locked(self) -> bool:
        """Return True if another worker currently holds the exclusive whole-bucket lock."""
        ...

    def is_busy(self, *, layer: str | None = None) -> bool:
        """Return True if a worker currently holds the bucket lock or the given layer's lock."""
        ...

    def prioritize_units(
        self,
        layer: str,
        unit_refs: Sequence[str],
        *,
        request_id: str | None = None,
    ) -> None:
        """Enqueue priority `unit_refs` for the active background worker on `layer`."""
        ...

    def list_priority_units(self, layer: str) -> list[str]:
        """Return distinct queued priority `unit_refs` for `layer`, ordered oldest-first."""
        ...

    def clear_priority_units(
        self,
        layer: str,
        unit_refs: Sequence[str],
        *,
        request_id: str | None = None,
    ) -> None:
        """Remove `unit_refs` from the priority queue for `layer` (optionally scoped to `request_id`)."""
        ...

    def reclaim(
        self,
        candidates: Iterable[str],
        *,
        unlink: Callable[[str], None],
        on_kept: Callable[[set[str], Mapping[str, RelationDescriptor], list[Mapping[str, RelationDescriptor]]], None] | None = None,
    ) -> None:
        """Check reachability and unlink each collectible part under pin and write coordination."""
        ...
