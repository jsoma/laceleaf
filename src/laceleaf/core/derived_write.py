"""Steps of `Core.publish_derived`: pin checks, live source refs, stale filtering, and output rows."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from ..errors import LaceleafError
from ..schema import q
from ..storage.catalog import JsonValue, RelationDescriptor, Transaction
from ..storage.graph import (
    InputPin,
    _attachments_registry,
    _check_dependencies_and_acyclic,
    _input_identity,
    _merge_cited_relations,
    _source_allows_file_children,
    _splitter_parent_ref,
    duckdb_ref,
)
from ..storage.row_types import _ROW_DELETED, _ROW_SEQ, _entity_prefix, _hashable_key
from .scan import _RevSnapshot

if TYPE_CHECKING:
    from .engine import Core


@dataclass(slots=True)
class LiveSources:
    """Live `unit_ref`s of a publish's sources, and whether this run's selection-tool calls count as live."""

    refs: set[str] = field(default_factory=set)
    by_source: list[tuple[RelationDescriptor, set[str]]] = field(default_factory=list)
    run_signatures: Mapping[str, str] | None = None
    accept_group_calls: bool = False

    def has(self, ref_val: str) -> bool:
        if ref_val in self.refs:
            return True
        if ref_val.startswith("_group:"):   # a selection tool's call, made from unchanged sources by this run
            return self.accept_group_calls and self.run_signatures is not None and ref_val in self.run_signatures
        for dep_desc, src_live in self.by_source:
            parent = _splitter_parent_ref(ref_val, allow_file_children=_source_allows_file_children(dep_desc))
            if parent is not None and parent in src_live:
                return True
        return False


def missing_input_stale_count(rows: Sequence[Mapping[str, Any]], completed_source_refs: Sequence[str] | None) -> int:
    """Every row is stale when a pinned input is gone; completed sources with no row count as stale too."""
    stale_count = len(rows)
    if completed_source_refs is not None:
        row_refs = {str(r["input_unit_ref"]) for r in rows if r.get("input_unit_ref") is not None}
        stale_count += sum(1 for ref in dict.fromkeys(completed_source_refs) if ref not in row_refs)
    return stale_count


def derived_dependencies(
    rels: Mapping[str, RelationDescriptor],
    name: str,
    all_inputs: Sequence[str],
    meta_extra: Mapping[str, JsonValue] | None,
) -> tuple[str, ...]:
    """Graph dependencies of the layer: its inputs (attached ones via the attachments registry) and extra sources."""
    att_reg = _attachments_registry(rels)
    att_reg_name = att_reg[0] if att_reg is not None else None
    graph_inputs: list[str] = []
    for dep in all_inputs:
        if dep in rels:
            graph_inputs.append(dep)
        elif att_reg_name is not None:
            graph_inputs.append(att_reg_name)
    extra_sources = [str(s) for s in (meta_extra or {}).get("sources") or () if str(s) in rels]
    return _check_dependencies_and_acyclic(rels, name, tuple(dict.fromkeys((*graph_inputs, *extra_sources))))


def pin_changes(
    core: Core, rels: Mapping[str, RelationDescriptor], pin: InputPin, current_identities: Mapping[str, Any],
) -> tuple[bool, bool]:
    """Whether pinned views/references changed, and whether those or the pinned sources changed."""

    def _current(dep: str) -> Any:
        return current_identities[dep] if dep in current_identities else _input_identity(rels, dep, core=core)

    inputs_changed = any(_current(dep) != expected for dep, expected in pin.pinned_identities.items())
    sources_changed = inputs_changed or any(_current(dep) != expected for dep, expected in pin.source_identities.items())
    return inputs_changed, sources_changed


def read_live_sources(
    core: Core, tx: Transaction, rels: Mapping[str, RelationDescriptor], pin: InputPin,
    live: LiveSources, requested: set[str],
) -> None:
    """Check only the batch's source refs and possible splitter parents."""
    if not requested:
        return
    candidates = requested | {
        parent for ref in requested if (parent := _splitter_parent_ref(ref, allow_file_children=True)) is not None
    }
    with core._read_cursor(_RevSnapshot(tx.revision, rels, uncommitted=True), targets=list(pin.sources)) as con:
        for src in pin.sources:
            src_desc = rels.get(src)
            if src_desc is not None:
                src_ref = duckdb_ref(src, src_desc)
            else:
                alias, dot, rel_name = src.partition(".")
                src_ref = f"{q(alias)}.{q(rel_name)}" if dot else duckdb_ref(src, None)
            dep_cols = {str(c).lower() for c, *_ in con.execute(f"DESCRIBE SELECT * FROM {src_ref}").fetchall()}
            if "unit_ref" not in dep_cols:
                continue
            rows = con.execute(
                f"SELECT unit_ref FROM {src_ref} WHERE unit_ref IN (SELECT unnest(?))", [list(candidates)]
            ).fetchall()
            src_live = {str(uref) for (uref,) in rows}
            live.refs.update(src_live)
            if src_desc is not None:
                live.by_source.append((src_desc, src_live))


def split_stale_rows(
    rows: Sequence[Mapping[str, Any]], *, inputs_changed: bool, sources_changed: bool, live: LiveSources,
) -> tuple[list[Mapping[str, Any]], set[str], int]:
    """Rows still valid against the live sources, the source refs they came from, and the stale row count."""
    valid_rows: list[Mapping[str, Any]] = []
    emitted_sources: set[str] = set()
    stale_count = 0
    for r in rows:
        if inputs_changed:
            stale_count += 1
            continue
        src = r.get("input_unit_ref")
        if src is None:
            if sources_changed:
                stale_count += 1
            else:
                valid_rows.append(r)
        elif not live.has(str(src)):
            stale_count += 1
        else:
            valid_rows.append(r)
            emitted_sources.add(str(src))
    return valid_rows, emitted_sources, stale_count


def cleared_sources(
    name: str,
    rows: Sequence[Mapping[str, Any]],
    *,
    completed_source_refs: Sequence[str] | None,
    existing: RelationDescriptor | None,
    run_signatures: Mapping[str, str] | None,
    has_src_col: bool,
    inputs_changed: bool,
    emitted_sources: set[str],
    live: LiveSources,
) -> tuple[list[str], int]:
    """Completed sources whose prior rows this publish clears, and how many completed sources are stale."""
    cleared: list[str] = []
    stale_count = 0
    if completed_source_refs is None:
        if existing is not None and has_src_col and not rows:
            raise LaceleafError(
                "invalid_argument",
                f"publish_derived({name!r}, []) on an existing derived relation requires completed_source_refs",
            )
        return cleared, stale_count
    for src_ref in dict.fromkeys(completed_source_refs):
        if inputs_changed or not live.has(src_ref):
            if src_ref not in emitted_sources:
                stale_count += 1
        elif (existing is not None or run_signatures is not None) and has_src_col and src_ref not in emitted_sources:
            cleared.append(src_ref)
    return cleared, stale_count


def _reused_entities(
    core: Core, existing: RelationDescriptor | None, valid_rows: Sequence[Mapping[str, Any]], *, prior_eligible: bool,
) -> list[tuple[str, int] | None]:
    """Per row, the `(entity, version)` of the prior row with the same source entity, `key`, and slot, if any."""
    prior_keyed: dict[tuple[str, Any, int], str] = {}
    if existing is not None and prior_eligible:
        incoming_entities = {
            _entity_prefix(str(src))
            for r in valid_rows
            if (src := r.get("input_unit_ref")) is not None and _hashable_key(r.get("key")) is not None
        }
        if incoming_entities:
            prior_keyed = core._prior_keyed_refs(existing, incoming_entities)
    reused: list[tuple[str, int] | None] = []
    incoming_slots: dict[tuple[str, Any], int] = {}
    for r in valid_rows:
        src = r.get("input_unit_ref")
        hk = _hashable_key(r.get("key"))
        matched: tuple[str, int] | None = None
        if prior_keyed and src is not None and hk is not None:
            src_ent = _entity_prefix(str(src))
            slot = incoming_slots.get((src_ent, hk), 0)
            incoming_slots[(src_ent, hk)] = slot + 1
            prior_ref = prior_keyed.get((src_ent, hk, slot))
            if prior_ref is not None:
                prior_ent, sep, prior_ver = prior_ref.rpartition(".")
                if sep and prior_ver.isdigit():
                    matched = (prior_ent, int(prior_ver))
        reused.append(matched)
    return reused


def derived_out_rows(
    core: Core,
    tx: Transaction,
    name: str,
    existing: RelationDescriptor | None,
    user_cols: list[str],
    valid_rows: Sequence[Mapping[str, Any]],
    cleared: Sequence[str],
    part_seq: int,
) -> list[dict[str, Any]]:
    """Output rows for the valid rows (reusing prior entities where they match) plus tombstones for cleared sources."""
    out_rows: list[dict[str, Any]] = []
    if valid_rows:
        prior_eligible = bool(existing is not None and existing.parts and "input_unit_ref" in user_cols and "key" in user_cols)
        reused = _reused_entities(core, existing, valid_rows, prior_eligible=prior_eligible)
        rev_num = next(iter(tx.allocate_ids("rev", 1))) if any(m is not None for m in reused) else 0
        fresh_count = sum(1 for m in reused if m is None)
        id_iter = iter(tx.allocate_ids(f"row:{name}", fresh_count) if fresh_count else range(0))
        for matched, r in zip(reused, valid_rows, strict=True):
            if matched is not None:
                prior_ent, prior_ver = matched
                unit_ref = f"{prior_ent}.{max(prior_ver + 1, rev_num)}"
            else:
                unit_ref = f"{name}:{next(id_iter)}.0"
            out_rows.append({"unit_ref": unit_ref, **{c: r.get(c) for c in user_cols}, _ROW_SEQ: part_seq, _ROW_DELETED: False})
    if cleared:
        tomb_ids = tx.allocate_ids(f"row:{name}", len(cleared))
        for uid, src_ref in zip(tomb_ids, cleared, strict=True):
            out_rows.append(
                {
                    "unit_ref": f"{name}:{uid}.0",
                    **{c: (src_ref if c == "input_unit_ref" else None) for c in user_cols},
                    _ROW_SEQ: part_seq,
                    _ROW_DELETED: True,
                }
            )
    return out_rows


def derived_meta(
    existing: RelationDescriptor | None,
    pin: InputPin,
    *,
    stale_count: int,
    filled: bool,
    meta_extra: Mapping[str, JsonValue] | None,
    cites: tuple[str, ...],
    saved_refs: set[str],
) -> dict[str, JsonValue]:
    meta: dict[str, JsonValue] = dict(existing.meta) if existing is not None else {}
    was_filled = bool(existing.meta.get("filled")) if existing is not None else False
    meta.update(
        {
            "pinned_revision": pin.revision,
            "last_stale": stale_count,
            "sources": list(pin.sources),
            "filled": bool(was_filled or filled),
        }
    )
    if meta_extra:
        meta.update(meta_extra)
    if cites:
        merged_cited = _merge_cited_relations(existing.meta if existing is not None else None, saved_refs)
        if merged_cited:
            meta["cited_relations"] = merged_cited
    return meta
