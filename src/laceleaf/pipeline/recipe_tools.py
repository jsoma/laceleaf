"""What identifies a recipe's tool, and how a later process gets the same tool back.

A module-level `@laceleaf.tool` with JSON settings is portable: the manifest keeps its import path and settings. A
later process imports it again and checks the import against the code fingerprint recorded when the recipe was
defined. A tool that cannot be imported, or whose code has changed since, leaves its recipe `needs_tool`: it is
not run until the job defines the recipe again.
"""
from __future__ import annotations

import importlib
import json
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from ..core.spec import ConfiguredTool, Tool, ToolTarget, fingerprint, takes_selection, unwrap_tool_fn
from ..errors import LaceleafError
from ..schema import digest

if TYPE_CHECKING:
    from ..bucket import Bucket


def made(tool: ToolTarget) -> Tool:
    if isinstance(tool, ConfiguredTool):
        return Tool(unwrap_tool_fn(tool.fn), tool.columns, tool.settings, tool.bindings)
    return Tool(unwrap_tool_fn(tool))


def identity(tool: ToolTarget, *, allow_selection: bool = False) -> dict[str, Any]:
    """The parts of a recipe's identity that come from its tool, with a digest per setting."""
    if isinstance(tool, ConfiguredTool) and (tool.using or tool.reference):
        raise LaceleafError("invalid_argument",
                         "a recipe runs a per-unit tool; give its inputs with define(..., using=, reference=)")
    if takes_selection(tool) and not allow_selection:
        raise LaceleafError(
            "invalid_argument",
            "a selection tool in define() needs group_by=; otherwise run selection tools with run()",
        )
    t = made(tool)
    ident: dict[str, Any] = {"tool": t.name, "code": t.code, "columns": t.columns,
                             "settings": {k: digest(fingerprint({k: v})) for k, v in sorted(t.settings.items())}}
    if isinstance(tool, ConfiguredTool) and tool.input:   # an override changes how the tool runs
        ident["input"] = tool.input
    return ident


def _portable_settings(settings: dict[str, Any], configure: Any) -> tuple[dict[str, Any], bool] | None:
    if not callable(configure):
        return settings, False
    out: dict[str, Any] = {}
    configured = False
    for k, v in settings.items():
        to_kwargs = getattr(v, "__laceleaf_portable_kwargs__", None)
        if callable(to_kwargs):
            extra = to_kwargs()
            if not isinstance(extra, dict):
                return None
            out.update(extra)
            configured = True
        else:
            out[k] = v
    return out, configured


def _verify_portable(
    tool: ToolTarget,
    raw: Any,
    path: str,
    port_settings: dict[str, Any],
    configure: Any,
    configured: bool,
) -> bool:
    try:
        if json.loads(json.dumps(port_settings)) != port_settings or _load(path) is not raw:
            return False
        if configured:
            assert callable(configure)
            rebuilt = configure(dict(port_settings))
            orig, check = made(tool), made(rebuilt)
            if check.code != orig.code or check.settings_sig != orig.settings_sig:
                return False
    except (TypeError, ValueError, ImportError, AttributeError, LaceleafError):
        return False
    return True


def portable(tool: ToolTarget) -> dict[str, Any] | None:
    """An import path and JSON settings that rebuild the same tool in another process, or None."""
    if isinstance(tool, ConfiguredTool):
        if tool.columns is not None:
            return None
        fn, settings = tool.fn, dict(tool.settings or {})
    else:
        fn, settings = tool, {}
    raw = unwrap_tool_fn(fn)
    module, qual = getattr(raw, "__module__", None), getattr(raw, "__qualname__", "")
    if not isinstance(module, str) or module == "__main__" or "<" in qual:
        return None
    configure = (getattr(raw, "__laceleaf__", None) or {}).get("configure") if isinstance(tool, ConfiguredTool) else None
    packed = _portable_settings(settings, configure)
    if packed is None:
        return None
    port_settings, configured = packed
    path = f"{module}:{qual}"
    if not _verify_portable(tool, raw, path, port_settings, configure, configured):
        return None
    record: dict[str, Any] = {"path": path, "settings": port_settings}
    if configured:
        record["configured"] = True
    if isinstance(tool, ConfiguredTool) and tool.input:
        record["input"] = tool.input
    return record


def _load(path: str) -> Any:
    module, _, qual = path.partition(":")
    found: Any = importlib.import_module(module)
    for part in qual.split("."):
        found = getattr(found, part)
    return unwrap_tool_fn(found)


def _rebuild_portable_tool(rec: dict[str, Any], record: dict[str, Any]) -> ToolTarget | None:
    try:
        raw = _load(record["path"])
        if record.get("configured"):
            configure = (getattr(raw, "__laceleaf__", None) or {}).get("configure")
            if not callable(configure):
                return None
            rebuilt = configure(dict(record["settings"] or {}))
            tool: ToolTarget = replace(
                rebuilt,
                batch=rec.get("batch"),
                input=record["input"] if record.get("input") else rebuilt.input,
            )
        else:
            tool = ConfiguredTool(
                fn=raw,
                settings=record["settings"] or None,
                batch=rec.get("batch"),
                input=record.get("input"),
            )
        t = made(tool)
        if t.code != rec["code"] or {k: digest(fingerprint({k: v})) for k, v in sorted(t.settings.items())} != rec["settings"]:
            return None
    except (ImportError, AttributeError, TypeError, ValueError, SyntaxError, LaceleafError):
        return None
    return tool


def tool_for(bucket: Bucket, rid: str, rec: dict[str, Any]) -> ToolTarget | None:
    """A recipe's tool: defined in this process, else imported from its portable record when its code still has
    the fingerprint the recipe was defined with."""
    found = bucket._recipe_tools.get(rid)
    if found is not None:
        return found
    record = rec.get("portable")
    if not record:
        return None
    tool = _rebuild_portable_tool(rec, record)
    if tool is None:
        return None
    bucket._recipe_tools[rid] = tool
    return tool
