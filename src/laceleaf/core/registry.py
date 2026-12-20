"""Shared thread-safe process-local engine registry for Laceleaf embedders and bundled `laceleaf_tools` tools."""
from __future__ import annotations

import functools
import inspect
import re
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, cast

from ..errors import LaceleafError
from .spec import ConfiguredTool, ToolFunction, _first_positional_keyword_name, code_fingerprint, resolve_paid


def inspect_accepted_options(fn: Callable[..., Any], allowed: frozenset[str]) -> frozenset[str]:
    """Return the subset of `allowed` keyword option names accepted by `fn`."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return frozenset()
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return allowed
    return allowed.intersection(
        p.name
        for p in params.values()
        if p.kind in (inspect.Parameter.KEYWORD_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    )


def copy_tool_metadata(wrapper: Any, decorated_tool: Any, *, copy_signature: bool = True) -> None:
    """Mirror `@laceleaf.tool` metadata (`.fn`, `.__laceleaf__`, and optionally `.__signature__`) onto a wrapper."""
    wrapper.fn = decorated_tool.fn
    wrapper.__laceleaf__ = dict(decorated_tool.__laceleaf__)
    wrapper.paid = resolve_paid(decorated_tool.__laceleaf__.get("paid", False), {})
    if copy_signature:
        wrapper.__signature__ = inspect.signature(decorated_tool.fn)


def wrap_bound_tool[**P, R](
    decorated_tool: ToolFunction[P, R],
    configure: Callable[[dict[str, Any]], ConfiguredTool],
    *,
    name: str | None = None,
    doc: str | None = None,
) -> ToolFunction[P, R]:
    """Wrap a `@laceleaf.tool` with custom configuration while preserving `ToolFunction[P, R]` typing and signature."""
    raw_fn = decorated_tool.fn
    first_kw = _first_positional_keyword_name(raw_fn)

    @functools.wraps(raw_fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        if args or (first_kw is not None and first_kw in kwargs):
            return raw_fn(*args, **kwargs)
        return configure(dict(kwargs))

    if name is not None:
        wrapper.__name__ = name
        wrapper.__qualname__ = name
    if doc is not None:
        wrapper.__doc__ = doc
    raw_fn.__laceleaf__["configure"] = configure  # type: ignore[attr-defined]
    copy_tool_metadata(wrapper, decorated_tool, copy_signature=False)
    return cast(ToolFunction[P, R], wrapper)


@dataclass(frozen=True, slots=True)
class EngineRef:
    """Registered implementation identity for configured settings and tool versions."""

    name: str
    version: str
    code_fp: str

    def __str__(self) -> str:
        return self.name

    @property
    def identity(self) -> tuple[str, str, str]:
        return self.name, self.version, self.code_fp

    def __laceleaf_fingerprint__(self) -> tuple[str | None, ...]:
        return self.identity

    def __laceleaf_portable_kwargs__(self) -> dict[str, Any] | None:
        return {"engine": self.name}


@dataclass(frozen=True, slots=True)
class EngineEntry(EngineRef):
    """Registered callable engine plus its recipe fingerprint metadata."""

    fn: Callable[..., Any]
    options: frozenset[str]


class EngineRegistry[RefT: EngineRef]:
    """Thread-safe name -> EngineEntry registry shared across Laceleaf embedders and bundled tools."""

    __slots__ = ("_label", "_allowed_options", "_ref_type", "_name_pattern", "_protected", "_lock", "_entries")

    def __init__(
        self,
        *,
        label: str,
        allowed_options: frozenset[str],
        ref_type: type[RefT],
        name_pattern: re.Pattern[str] | None = None,
        protected: frozenset[str] = frozenset(),
    ) -> None:
        self._label = label
        self._allowed_options = allowed_options
        self._ref_type = ref_type
        self._name_pattern = name_pattern
        self._protected = protected
        self._lock = threading.Lock()
        self._entries: dict[str, EngineEntry] = {}

    def register(self, name: str, fn: Callable[..., Any], *, version: str | int = "1") -> None:
        if not isinstance(name, str) or not name.strip():
            raise LaceleafError("invalid_argument", f"{self._label} name must be a non-empty string")
        if self._name_pattern is not None and not self._name_pattern.fullmatch(name):
            raise LaceleafError(
                "invalid_argument",
                f"{self._label} name {name!r} does not match {self._name_pattern.pattern}",
            )
        if not callable(fn):
            raise LaceleafError("invalid_argument", f"{self._label} must be callable")
        if isinstance(version, bool) or not isinstance(version, (str, int)) or not str(version).strip():
            raise LaceleafError("invalid_argument", f"{self._label} version must be a non-empty string or integer")
        entry = EngineEntry(
            name=name,
            fn=fn,
            version=str(version),
            code_fp=code_fingerprint(fn),
            options=inspect_accepted_options(fn, self._allowed_options),
        )
        with self._lock:
            self._entries[name] = entry

    def unregister(self, name: str) -> None:
        if name in self._protected:
            raise LaceleafError("invalid_argument", f"built-in {self._label} {name!r} cannot be unregistered")
        with self._lock:
            self._entries.pop(name, None)

    def names(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(sorted(self._entries))

    def lookup(self, name: str) -> EngineEntry | None:
        with self._lock:
            return self._entries.get(name)

    def get(self, engine: str | RefT) -> EngineEntry:
        name = getattr(engine, "name", engine) if isinstance(engine, self._ref_type) else engine
        with self._lock:
            entry = self._entries.get(str(name)) if isinstance(name, str) else None
        if entry is None:
            raise LaceleafError(
                "invalid_argument",
                f"no {self._label} named {name!r} is registered; available: {list(self.names())}",
            )
        return entry

    def bind(self, raw_engine: Any) -> tuple[EngineEntry, RefT]:
        if isinstance(raw_engine, str):
            entry = self.get(raw_engine)
            return entry, self._ref_type(*entry.identity)
        if isinstance(raw_engine, self._ref_type):
            entry = self.get(raw_engine)
            return entry, raw_engine
        raise LaceleafError(
            "invalid_argument",
            f"engine must be a registered {self._label} name, not {raw_engine!r}; available: {list(self.names())}",
        )

    def version_tag(self, tool_version: str, settings: Mapping[str, Any], *, default: str) -> str:
        raw = settings.get("engine")
        entry = self.get(default if raw is None else raw)
        return ":".join((tool_version, *entry.identity))

    def version_tag_fn(self, tool_version: str, *, default: str) -> Callable[[dict[str, Any]], str]:
        def _tag(settings: dict[str, Any]) -> str:
            return self.version_tag(tool_version, settings, default=default)

        return _tag
