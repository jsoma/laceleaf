"""The public unit one saved call of a file collection, splitter or chunk run receives on the core.

Everything is read at the selection's own revision (`spec.source`), which a held Relation may pin earlier than
the run's plan: the file row, its blob, and a chunk's parent all come from that revision together."""
from __future__ import annotations

import json
from collections.abc import Mapping
from contextlib import suppress
from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..core.engine import duckdb_ref
from ..errors import LaceleafError
from ..media.byte_facts import file_text
from ..schema import lit
from ..sources.files import _blob_path
from ..storage.refs import FileUnit, page_ref, parse_chunk, parse_file_unit, parse_region
from ..units import Box, Chunk, Clip, File, Page, PluginUnit, Region, Unit, plugins

if TYPE_CHECKING:
    from .plan import RunSpec

_FILES = "_files__"


def is_unit_ref(ref: str) -> bool:
    """Whether `ref` is a file collection's unit (file, page, clip, plugin unit), a chunk, or a region."""
    return ref.startswith(_FILES) or parse_chunk(ref) is not None or parse_region(ref) is not None


def build_unit(spec: RunSpec, row: Mapping[str, Any], ctx: Any, *, using: list[list[dict[str, Any]]] | None = None,
               using_sig: str = "") -> Unit:
    """The File, Page, Clip, Chunk or PluginUnit for pinned source `row`, attached to run context `ctx`, with this
    unit's `using=` rows and their signature when the run has any."""
    unit = _build(spec, row, ctx)
    unit._using, unit._using_sig = [] if using is None else using, using_sig
    return unit


def _build(spec: RunSpec, row: Mapping[str, Any], ctx: Any) -> Unit:
    ref = str(row["unit_ref"])
    chunk = parse_chunk(ref)
    if chunk is not None:
        return _chunk(spec, ref, chunk, row, ctx)
    region = parse_region(ref)
    if region is not None:
        return _row_clip(spec, ref, row, ctx) if region.tag == "t" else _region(spec, ref, region, row, ctx)
    prefix = ref.partition(":")[0]
    parsed = parse_file_unit(prefix, ref) if prefix.startswith(_FILES) else None
    if parsed is None:
        raise LaceleafError("invalid_argument", f"{ref!r} is not a unit of a file collection")
    file_row, path = _file(spec, prefix, parsed.file_ref, ref)
    if parsed.plugin_kind is not None:
        unit = _new(PluginUnit, ref, ctx)
        unit.kind, unit.unit_id = parsed.plugin_kind, str(parsed.plugin_id)
        if row.get("data_json") is not None:
            unit.data = dict(json.loads(str(row["data_json"])))
        else:
            unit.data = deepcopy(plugin_payload_for_ref(spec, ref, parsed, path))
        unit._file_ref = parsed.file_ref
    elif parsed.clip is not None:
        assert parsed.step_us is not None
        unit = _new(Clip, ref, ctx)
        dur_us, idx, step = round(float(file_row["duration"]) * 1_000_000), parsed.clip, parsed.step_us
        t1_us = dur_us if idx == (dur_us - 1) // step else (idx + 1) * step
        unit.t0, unit.t1, unit.step = idx * step / 1_000_000, t1_us / 1_000_000, step / 1_000_000
        unit.duration, unit.file_duration = unit.t1 - unit.t0, file_row["duration"]
        unit._file_ref = parsed.file_ref
    elif parsed.page is not None:
        unit = _new(Page, ref, ctx)
        unit.number, unit.page_count = parsed.page, file_row["page_count"]
    else:
        unit = _new(File, ref, ctx)
        for attr in ("page_count", "duration", "added_at", "error", "kind", "mime"):
            setattr(unit, attr, file_row.get(attr))
    unit.file, unit.path = file_row["file"], path
    return unit


def _new[U: Unit](cls: type[U], ref: str, ctx: Any) -> U:
    unit: U = cls.__new__(cls)
    unit.ref, unit._run, unit._using, unit._prior, unit._using_sig = ref, ctx, [], None, ""
    return unit


def _file(spec: RunSpec, prefix: str, file_ref: str, ref: str) -> tuple[dict[str, Any], str]:
    """The collection row of `file_ref` and its blob's path, both at the selection's revision."""
    assert spec.source is not None
    cache: dict[tuple[str, str], tuple[dict[str, Any], str]] | None = getattr(spec, "_file_cache", None)
    if cache is None:
        cache = {}
        with suppress(AttributeError):
            spec._file_cache = cache  # type: ignore[attr-defined]
    key = (prefix, file_ref)
    cached = cache.get(key)
    if cached is not None:
        cached_row, cached_path = cached
        if not Path(cached_path).is_file():
            raise LaceleafError("gone", f"the bytes of {ref!r} are no longer in this bucket")
        return dict(cached_row), cached_path
    raw_desc = spec.source.rev.relations.get(prefix)
    collection = (
        str(raw_desc.meta["public_name"])
        if raw_desc is not None and isinstance(raw_desc.meta.get("public_name"), str)
        else prefix[len(_FILES):]
    )
    spec.ensure_bound([collection])
    cur = spec.source.con.execute(
        f"SELECT * FROM {duckdb_ref(collection, spec.source.rev.relations.get(collection))} WHERE unit_ref = {lit(file_ref)}"
    )
    names = [d[0] for d in cur.description]
    found = cur.fetchone()
    if found is None or not found[names.index("blob")]:
        raise LaceleafError("gone", f"{ref!r} is not a current unit of {collection!r} at this selection's revision")
    file_row = dict(zip(names, found, strict=True))
    path = _blob_path(spec.bucket, str(file_row["blob"]))
    if not path.is_file():
        raise LaceleafError("gone", f"the bytes of {ref!r} are no longer in this bucket")
    path_str = str(path)
    cache[key] = (file_row, path_str)
    return dict(file_row), path_str


def plugin_payload_for_ref(spec: RunSpec, ref: str, parsed: FileUnit, path: str | None = None) -> dict[str, Any]:
    """Resolve a ref-only projection once per parent file and adapter for this plan/run."""
    kind = parsed.plugin_kind
    assert kind is not None and parsed.plugin_id is not None
    key = (parsed.file_ref, kind)
    if key not in spec.part_payloads:
        adapter = plugins.get_unit_adapter(kind)
        if adapter is None:
            raise LaceleafError("invalid_argument", f"no unit adapter is registered for kind {kind!r}")
        if path is None:
            _, path = _file(spec, ref.partition(":")[0], parsed.file_ref, ref)
        spec.part_payloads[key] = plugins.enumerate_unique_units(adapter, Path(path))
    data = spec.part_payloads[key].get(parsed.plugin_id)
    if data is None:
        raise LaceleafError("gone", f"{ref!r} is no longer a unit its file holds")
    return data


def _chunk(spec: RunSpec, ref: str, parsed: Any, row: Mapping[str, Any], ctx: Any) -> Chunk:
    """A chunk keeps its parent's keys and what it cites: a text file's name and blob, or the relation's name."""
    assert spec.source is not None
    unit = _new(Chunk, ref, ctx)
    unit.parent_ref, unit.field, unit.char_start, unit.char_end = parsed.parent_ref, parsed.field, parsed.start, parsed.end
    home = parsed.parent_ref.partition(":")[0]
    cut = row.get("parent_ref") == parsed.parent_ref and row.get("text") is not None   # the splitter's own row
    if home.startswith(_FILES):
        parent, unit.path = _file(spec, home, parsed.parent_ref, ref)
        unit.source, unit.keys = parent["file"], {"file": parent["file"]}
        whole = None if cut else file_text(unit.path)
    else:
        desc = spec.source.rev.relations.get(home)
        if desc is None:
            raise LaceleafError("gone", f"{ref!r} is a chunk of {home!r}, which this selection's revision does not hold")
        keys = list(desc.keys) if desc.policy != "derived" else [k for k, _ in desc.meta.get("source_keys") or ()]
        spec.ensure_bound([home])
        cur = spec.source.con.execute(f"SELECT * FROM {duckdb_ref(home)} WHERE unit_ref = {lit(parsed.parent_ref)}")
        names = [d[0] for d in cur.description]
        found = cur.fetchone()
        if found is None:
            raise LaceleafError("gone", f"the row {ref!r} was cut from is not current at this selection's revision")
        parent = dict(zip(names, found, strict=True))
        unit.source, unit.path, unit.keys = home, None, {k: parent.get(k) for k in keys}
        whole = None if cut else str(parent.get(parsed.field) or "")
    unit.text = str(row["text"]) if whole is None else whole[parsed.start:parsed.end]
    return unit


def _row_clip(spec: RunSpec, ref: str, row: Mapping[str, Any], ctx: Any) -> Clip:
    """The clip `[t0, t1)` a saved row defines over the file `_target_ref` names."""
    target_ref = row.get("_target_ref")
    t_prefix = target_ref.partition(":")[0] if isinstance(target_ref, str) else ""
    parsed = parse_file_unit(t_prefix, str(target_ref)) if t_prefix.startswith(_FILES) else None
    if parsed is None:
        raise LaceleafError("gone", f"clip {ref!r} is missing its file reference")
    file_row, path = _file(spec, t_prefix, parsed.file_ref, ref)
    try:
        t0, t1 = float(row["t0"]), float(row["t1"])
    except (KeyError, TypeError, ValueError) as exc:
        raise LaceleafError("invalid_argument", f"clip {ref!r} is missing valid t0, t1") from exc
    unit = _new(Clip, ref, ctx)
    unit.t0, unit.t1, unit.duration = t0, t1, t1 - t0
    unit.step, unit.file_duration = t1 - t0, file_row["duration"]
    unit.file, unit.path, unit._file_ref = file_row["file"], path, parsed.file_ref
    return unit


def _region(spec: RunSpec, ref: str, parsed: Any, row: Mapping[str, Any], ctx: Any) -> Region:
    """Build a `Region` unit pinned to its target file/page and normalized `Box`."""
    raw_target = row.get("_target_ref")
    if isinstance(raw_target, str) and raw_target:
        target_ref = raw_target
    elif parsed.parent_ref.startswith(_FILES):
        target_ref = page_ref(parsed.parent_ref, parsed.page) if parsed.page is not None else parsed.parent_ref
    else:
        raise LaceleafError("gone", f"region {ref!r} is missing its target file/page reference")
    t_prefix = target_ref.partition(":")[0]
    parsed_target = parse_file_unit(t_prefix, target_ref) if t_prefix.startswith(_FILES) else None
    if parsed_target is None:
        raise LaceleafError("gone", f"region {ref!r} target {target_ref!r} is not a valid file or page unit")
    file_row, path = _file(spec, t_prefix, parsed_target.file_ref, ref)
    page_val = parsed_target.page
    if page_val is None and row.get("page") is not None:
        page_val = int(row["page"])
    try:
        x0, y0, x1, y1 = float(row["x0"]), float(row["y0"]), float(row["x1"]), float(row["y1"])
    except (KeyError, TypeError, ValueError) as exc:
        raise LaceleafError("invalid_argument", f"region {ref!r} is missing valid box coordinates") from exc
    unit = _new(Region, ref, ctx)
    unit.file = str(file_row["file"])
    unit.path = path
    unit.page = page_val
    unit.page_count = int(file_row["page_count"]) if file_row.get("page_count") is not None else None
    unit.box = Box(x0, y0, x1, y1, page=page_val)
    unit._file_ref = parsed_target.file_ref
    unit._target_ref = target_ref
    unit._parent_ref = parsed.parent_ref
    return unit
