"""Steps of `Core._write_keyed_like`: argument checks, schema resolution, key planning, and part building."""
from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ..errors import LaceleafError
from ..schema import POINT_DUCK_TYPE
from ..storage.catalog import JsonValue, RelationDescriptor, Transaction
from ..storage.graph import WriteSummary, _merge_cited_relations
from ..storage.row_types import (
    _INT_DUCK_TYPES,
    _ROW_DELETED,
    _ROW_HASH,
    _ROW_SEQ,
    RawArrowValue,
    _canonicalize_raw_arrow,
    _contains_point,
    _core_duck_to_arrow,
    _normalize_key,
    _normalize_point_value,
    _resolve_schema,
    _row_hash,
    _rows_to_arrow,
)
from .scan import _NoOpWrite

if TYPE_CHECKING:
    import pyarrow as pa

    from .engine import Core

KeyTuple = tuple[Any, ...]


@dataclass(frozen=True, slots=True)
class RowRef:
    """A keyless table's row identity: its `unit_ref` (stored rows) or its position in this write (new rows)."""

    unit_ref: str | None = None
    position: int = -1


@dataclass(slots=True)
class KeyPlan:
    """Current key state of the relation and how the incoming rows, rekeys, and deletes map onto it."""

    name: str
    mode: str
    key_tuple: tuple[str, ...]
    user_cols: list[str]
    current_map: dict[KeyTuple, tuple[str, str]]
    current_shas: dict[KeyTuple, str | None]
    has_sha_col: bool
    incoming_by_key: dict[KeyTuple, dict[str, Any]]
    rekey_to_old: dict[KeyTuple, KeyTuple]
    rekeyed_old_set: set[KeyTuple]
    delete_targets: list[KeyTuple]
    tombstone_keys: list[KeyTuple]
    unchanged_keys: frozenset[KeyTuple] = frozenset()


@dataclass(slots=True)
class RowCounts:
    added: int
    changed: int
    unchanged: int
    removed: int
    new_keys: list[KeyTuple]
    needs_rev_bump: bool


def check_keyed_args(
    name: str,
    rows: Sequence[Mapping[str, Any]],
    *,
    mode: str,
    key_tuple: tuple[str, ...],
    sequence: str | None,
    cite_columns: Sequence[str],
    partial: bool = False,
) -> None:
    if mode not in ("append", "replace"):
        raise LaceleafError(
            "invalid_argument",
            f"mode must be 'append' or 'replace', not {mode!r}: 'append' upserts by key (adds new keys and "
            "updates rows whose key exists), 'replace' makes these rows the whole table",
        )
    if type(partial) is not bool:
        raise LaceleafError("invalid_argument", f"partial must be a bool, not {partial!r}")
    if partial and mode != "append":
        raise LaceleafError("invalid_argument", "partial=True requires mode='append'")
    if not key_tuple:
        _check_keyless_args(name, sequence=sequence, partial=partial)
        return
    if sequence is None:
        return
    if mode != "append":
        raise LaceleafError("invalid_argument", "sequence= requires mode='append'")
    if sequence not in key_tuple:
        raise LaceleafError("invalid_argument", f"sequence column {sequence!r} must be one of key={list(key_tuple)}")
    if sequence in cite_columns:
        raise LaceleafError("type_mismatch", f"sequence column {sequence!r} cannot be a Citation column")
    for r in rows:
        if sequence in r and r[sequence] is not None:
            raise LaceleafError(
                "invalid_argument",
                f"relation {name!r} assigns {sequence!r}; rows must omit it or set it to None",
            )


def _check_keyless_args(name: str, *, sequence: str | None, partial: bool) -> None:
    if partial:
        raise LaceleafError(
            "invalid_argument",
            f"partial=True needs a key to merge on, and table {name!r} has none; pass key= to key it",
        )
    if sequence is not None:
        raise LaceleafError(
            "invalid_argument",
            f"sequence={sequence!r} numbers a key column, and table {name!r} has no key; "
            f"pass key={sequence!r} (or a key list that includes it)",
        )


def check_existing(
    name: str,
    existing: RelationDescriptor | None,
    *,
    policy: str,
    key_tuple: tuple[str, ...],
    partial: bool = False,
) -> None:
    if existing is None:
        if partial:
            raise LaceleafError("invalid_argument", f"partial=True requires an existing table; {name!r} does not exist")
        return
    if existing.policy != policy:
        raise LaceleafError("policy_violation", f"{name!r} has policy {existing.policy!r}, not {policy!r}")
    if partial and policy != "keyed":
        raise LaceleafError("invalid_argument", "partial=True is only supported for keyed tables")
    if existing.keys != key_tuple:
        raise LaceleafError("key_differs", f"{name!r} is keyed by {list(existing.keys)}, not {list(key_tuple)}")


def strip_untouched_unit_ref(
    name: str,
    rows: Sequence[Mapping[str, Any]],
    *,
    key_tuple: tuple[str, ...],
    current_map: Mapping[KeyTuple, tuple[str, str]],
    sequence: str | None = None,
) -> Sequence[Mapping[str, Any]]:
    """Strip untouched `unit_ref` values on an existing keyed table; reject bogus or mismatched ones."""
    if not any("unit_ref" in r for r in rows):
        return rows
    out: list[dict[str, Any]] = []
    for r in rows:
        if "unit_ref" not in r:
            out.append(dict(r))
            continue
        val = r["unit_ref"]
        if val is not None:
            if sequence is not None:
                raise LaceleafError(
                    "invalid_argument",
                    f"relation {name!r} manages unit_ref automatically; cannot set unit_ref={val!r} on sequenced rows",
                )
            kt = tuple(r.get(k) for k in key_tuple)
            stored = current_map.get(kt)
            if stored is None or val != stored[0]:
                expected = stored[0] if stored is not None else None
                key_disp = kt[0] if len(key_tuple) == 1 else kt
                raise LaceleafError(
                    "invalid_argument",
                    f"unit_ref is managed by laceleaf and cannot be modified for {name!r} "
                    f"(key={key_disp!r}: expected {expected!r}, got {val!r}); "
                    f"omit unit_ref or pass the row's stored unit_ref unchanged",
                )
        out.append({k: v for k, v in r.items() if k != "unit_ref"})
    return out


def split_keyless_unit_refs(rows: Sequence[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], list[KeyTuple]]:
    """Every row written to a keyless table is a new row: a `unit_ref` it carries (say, read back with
    `.to_records()`) is dropped, and laceleaf assigns a fresh one."""
    out = [{k: v for k, v in r.items() if k != "unit_ref"} for r in rows]
    return out, [(RowRef(position=i),) for i in range(len(out))]


def merge_partial_rows(
    norm_rows: Sequence[Mapping[str, Any]],
    stored_by_key: Mapping[KeyTuple, Mapping[str, Any]],
    *,
    key_tuple: tuple[str, ...],
    user_cols: Sequence[str],
) -> tuple[list[dict[str, Any]], frozenset[KeyTuple]]:
    """Merge partial incoming rows over stored rows per key, defaulting omitted columns on new keys to None."""
    merged: list[dict[str, Any]] = []
    unchanged: set[KeyTuple] = set()
    for r in norm_rows:
        kt = tuple(r.get(k) for k in key_tuple)
        stored = stored_by_key.get(kt)
        if stored is not None:
            combined = {**stored, **r}
            if _row_hash(combined, user_cols) == _row_hash(stored, user_cols):
                unchanged.add(kt)
            merged.append(combined)
        else:
            merged.append({**dict.fromkeys(user_cols), **r})
    return merged, frozenset(unchanged)


def merged_cite_columns(
    existing: RelationDescriptor | None, cite_columns: Sequence[str], *, allow_new_cols: bool,
) -> tuple[str, ...]:
    requested = tuple(dict.fromkeys(cite_columns))
    if existing is None:
        return requested
    if allow_new_cols:
        return tuple(dict.fromkeys((*existing.cite_columns, *requested)))
    return existing.cite_columns


def check_declared_sequence_type(sequence: str | None, merged_extra: Mapping[str, str] | None) -> None:
    if sequence is None or not merged_extra or sequence not in merged_extra:
        return
    declared_seq = merged_extra[sequence].upper()
    if declared_seq not in _INT_DUCK_TYPES:
        raise LaceleafError("type_mismatch", f"sequence column {sequence!r} must be an integer column, not {declared_seq!r}")


def resolve_keyed_schema(
    name: str,
    norm_rows: Sequence[Mapping[str, Any]],
    existing: RelationDescriptor | None,
    *,
    merged_extra: Mapping[str, str] | None,
    sequence: str | None,
    cites: tuple[str, ...],
    key_tuple: tuple[str, ...],
    allow_new_cols: bool,
    partial: bool = False,
) -> tuple[tuple[str, str], ...]:
    """Resolve the relation schema and check that the sequence column is an integer and every key column exists."""
    omittable: list[str] = list(cites)
    if sequence is not None:
        omittable.append(sequence)
    if partial and existing is not None:
        key_set = set(key_tuple)
        omittable.extend(c for c, _ in existing.schema if c not in key_set)
    schema = _resolve_schema(
        name,
        norm_rows,
        existing,
        extra_schema=merged_extra,
        leading_cols=(sequence,) if sequence is not None else (),
        forced_types=(
            {sequence: "BIGINT"}
            if (sequence is not None and existing is None and sequence not in (merged_extra or {}))
            else None
        ),
        omittable_cols=tuple(dict.fromkeys(omittable)),
        allow_new_columns=allow_new_cols,
    )
    if sequence is not None:
        seq_type = dict(schema).get(sequence, "").upper()
        if seq_type not in _INT_DUCK_TYPES:
            raise LaceleafError("type_mismatch", f"sequence column {sequence!r} must be an integer column, not {seq_type!r}")
    schema_map = dict(schema)
    for k in key_tuple:
        if k not in schema_map:
            if not norm_rows:
                key_arg = repr(key_tuple[0]) if len(key_tuple) == 1 else repr(list(key_tuple))
                raise LaceleafError(
                    "invalid_argument",
                    f"key column {k!r} missing from rows: cannot create keyed table {name!r} from empty rows; "
                    f"check 'if {name!r} in b.names()' before reading, and call "
                    f"b.add_table({name!r}, rows, key={key_arg}, mode='append') on the first non-empty write",
                )
            raise LaceleafError("invalid_argument", f"key column {k!r} missing from rows")
        k_type = schema_map[k]
        if k_type in (POINT_DUCK_TYPE, f"{POINT_DUCK_TYPE}[]"):
            raise LaceleafError("invalid_argument", f"column {k!r} has type {k_type} and cannot be used as a table key")
    return schema


def canonicalize_raw_rows(
    norm_rows: list[dict[str, Any]], schema: tuple[tuple[str, str], ...],
) -> list[dict[str, Any]]:
    if not norm_rows:
        return norm_rows
    has_raw = any(isinstance(v, RawArrowValue) for r in norm_rows for v in r.values())
    has_pt = any(_contains_point(v) for r in norm_rows for v in r.values())
    if not (has_raw or has_pt):
        return norm_rows
    schema_pa = {c: _core_duck_to_arrow(t) for c, t in schema} if has_raw else {}
    return [
        {
            c: (
                _canonicalize_raw_arrow(v, schema_pa[c])
                if isinstance(v, RawArrowValue) and c in schema_pa
                else (_normalize_point_value(v) if has_pt else v)
            )
            for c, v in r.items()
        }
        for r in norm_rows
    ]


def assign_sequence(
    tx: Transaction,
    name: str,
    sequence: str | None,
    key_tuple: tuple[str, ...],
    norm_rows: list[dict[str, Any]],
    current_map: Mapping[KeyTuple, tuple[str, str]],
) -> tuple[list[dict[str, Any]], range | None]:
    """Give each row the next sequence id, skipping past any id already present in the relation."""
    if sequence is None:
        return norm_rows, None
    if not norm_rows:
        return norm_rows, range(0)
    seq_idx = key_tuple.index(sequence)
    max_existing = max((int(kt[seq_idx]) for kt in current_map if kt[seq_idx] is not None), default=0)
    assigned_ids = tx.allocate_ids(f"seq:{name}:{sequence}", len(norm_rows))
    if assigned_ids.start <= max_existing:
        bump = max_existing - assigned_ids.start + 1
        tx.allocate_ids(f"seq:{name}:{sequence}", bump)
        assigned_ids = range(max_existing + 1, max_existing + 1 + len(norm_rows))
    return [{**r, sequence: sid} for r, sid in zip(norm_rows, assigned_ids, strict=True)], assigned_ids


def _matches_expected(
    expected_map: Mapping[KeyTuple, str | None], current_map: Mapping[KeyTuple, tuple[str, str]], kt: KeyTuple,
) -> bool:
    if kt not in expected_map:
        return True
    exp = expected_map[kt]
    cur = current_map.get(kt)
    return (cur is None) if exp is None else (cur is not None and cur[0] == exp)


def _check_expected_keyed(
    name: str,
    expected_unit_refs: Mapping[Any, str | None],
    expected_map: Mapping[KeyTuple, str | None],
    current_map: Mapping[KeyTuple, tuple[str, str]],
    n_keys: int,
) -> None:
    for raw_k, expected_ref in expected_unit_refs.items():
        kt = _normalize_key(raw_k, n_keys)
        if not _matches_expected(expected_map, current_map, kt):
            cur = current_map.get(kt)
            raise LaceleafError(
                "conflict",
                f"stale edit for key {raw_k!r} in {name!r}: expected {expected_ref!r}, found {cur[0] if cur else None!r}",
            )


def _index_incoming(
    name: str,
    norm_rows: Sequence[Mapping[str, Any]],
    key_tuple: tuple[str, ...],
    user_cols: Sequence[str],
    row_ids: Sequence[KeyTuple] | None = None,
) -> dict[KeyTuple, dict[str, Any]]:
    incoming_by_key: dict[KeyTuple, dict[str, Any]] = {}
    for i, r in enumerate(norm_rows):
        if key_tuple:
            kt = tuple(r.get(k) for k in key_tuple)
        else:
            kt = row_ids[i] if row_ids is not None else (RowRef(position=i),)
        if kt in incoming_by_key:
            shown = kt[0].unit_ref if not key_tuple else kt
            raise LaceleafError("duplicate_key", f"duplicate {'unit_ref' if not key_tuple else 'key'} {shown!r} in single write to {name!r}")
        incoming_by_key[kt] = {c: r.get(c) for c in user_cols}
    return incoming_by_key


def _rekey_edges(
    name: str, rekey: Mapping[Any, Any] | None, n_keys: int, incoming_by_key: Mapping[KeyTuple, Any],
) -> list[tuple[KeyTuple, KeyTuple]]:
    """Validated `(old, new)` rekey pairs whose new key is among the incoming rows."""
    edges: list[tuple[KeyTuple, KeyTuple]] = []
    if not rekey:
        return edges
    seen_src: set[KeyTuple] = set()
    seen_dst: set[KeyTuple] = set()
    for raw_old, raw_new in rekey.items():
        old_kt = _normalize_key(raw_old, n_keys)
        new_kt = _normalize_key(raw_new, n_keys)
        if old_kt == new_kt:
            continue
        if new_kt in seen_dst:
            raise LaceleafError("invalid_argument", f"duplicate rekey target {raw_new!r} in {name!r}")
        if old_kt in seen_src:
            raise LaceleafError("invalid_argument", f"duplicate rekey source {raw_old!r} in {name!r}")
        seen_src.add(old_kt)
        seen_dst.add(new_kt)
        if new_kt in incoming_by_key:
            edges.append((old_kt, new_kt))
    return edges


def _files_preflight_conflicts(
    expected_map: Mapping[KeyTuple, str | None],
    current_map: Mapping[KeyTuple, tuple[str, str]],
    incoming_by_key: Mapping[KeyTuple, Any],
    delete_key_set: set[KeyTuple],
    rekey_edges: Sequence[tuple[KeyTuple, KeyTuple]],
    n_keys: int,
) -> list[Any]:
    """Keys whose expected `unit_ref` no longer holds, excusing a delete or move that already happened."""
    rekey_by_old = dict(rekey_edges)
    rekey_targets = {new_kt for _, new_kt in rekey_edges}
    conflict_list: list[Any] = []
    for kt, exp in expected_map.items():
        if _matches_expected(expected_map, current_map, kt):
            continue
        if current_map.get(kt) is None and exp is not None:
            if kt in delete_key_set and kt not in incoming_by_key and kt not in rekey_by_old:
                continue
            if kt in rekey_by_old and kt not in rekey_targets:
                dst = rekey_by_old[kt]
                if dst not in current_map and _matches_expected(expected_map, current_map, dst):
                    continue
        conflict_list.append(kt[0] if n_keys == 1 else kt)
    return conflict_list


def plan_keys(
    *,
    name: str,
    policy: str,
    mode: str,
    key_tuple: tuple[str, ...],
    user_cols: list[str],
    norm_rows: Sequence[Mapping[str, Any]],
    current_map: dict[KeyTuple, tuple[str, str]],
    current_shas: dict[KeyTuple, str | None],
    has_sha_col: bool,
    expected_unit_refs: Mapping[Any, str | None] | None,
    rekey: Mapping[Any, Any] | None,
    delete_keys: Sequence[Any] | None,
    assigned_ids: range | None,
    unchanged_keys: frozenset[KeyTuple] = frozenset(),
    row_ids: Sequence[KeyTuple] | None = None,
) -> KeyPlan:
    """Check expected `unit_ref`s, index the incoming rows, and resolve rekeys and deletes into tombstones."""
    n_keys = len(key_tuple)
    expected_map: dict[KeyTuple, str | None] = (
        {_normalize_key(raw_k, n_keys): exp for raw_k, exp in expected_unit_refs.items()}
        if expected_unit_refs
        else {}
    )
    if expected_unit_refs and policy == "keyed":
        _check_expected_keyed(name, expected_unit_refs, expected_map, current_map, n_keys)
    incoming_by_key = _index_incoming(name, norm_rows, key_tuple, user_cols, row_ids)
    edges = _rekey_edges(name, rekey, n_keys, incoming_by_key)
    delete_key_set = {_normalize_key(raw_k, n_keys) for raw_k in delete_keys} if delete_keys else set()
    if expected_map and policy == "files":
        conflict_list = _files_preflight_conflicts(
            expected_map, current_map, incoming_by_key, delete_key_set, edges, n_keys
        )
        if conflict_list:
            raise _NoOpWrite(
                WriteSummary(
                    unchanged=len(current_map),
                    assigned_ids=assigned_ids,
                    conflicts=tuple(dict.fromkeys(conflict_list)),
                )
            )
    rekey_to_old = {new_kt: old_kt for old_kt, new_kt in edges if old_kt in current_map}
    rekeyed_old_set = set(rekey_to_old.values())
    rekey_tombstones = [old_kt for old_kt in dict.fromkeys(rekey_to_old.values()) if old_kt not in incoming_by_key]
    delete_targets = list(
        dict.fromkeys(
            kt
            for raw_k in delete_keys or ()
            if (kt := _normalize_key(raw_k, n_keys)) in current_map
            and kt not in incoming_by_key
            and kt not in rekeyed_old_set
        )
    )
    tombstone_keys = list(dict.fromkeys((*rekey_tombstones, *delete_targets))) if mode == "append" else []
    return KeyPlan(
        name=name,
        mode=mode,
        key_tuple=key_tuple,
        user_cols=user_cols,
        current_map=current_map,
        current_shas=current_shas,
        has_sha_col=has_sha_col,
        incoming_by_key=incoming_by_key,
        rekey_to_old=rekey_to_old,
        rekeyed_old_set=rekeyed_old_set,
        delete_targets=delete_targets,
        tombstone_keys=tombstone_keys,
        unchanged_keys=unchanged_keys,
    )


def _same_file_bytes(plan: KeyPlan, current_kt: KeyTuple, rec: Mapping[str, Any]) -> bool:
    return plan.has_sha_col and rec.get("sha256") == plan.current_shas.get(current_kt)


def _is_new_key(plan: KeyPlan, kt: KeyTuple) -> bool:
    return kt not in plan.current_map or kt in plan.rekeyed_old_set


def count_rows(plan: KeyPlan) -> RowCounts:
    """Classify each incoming row as added, changed, or unchanged, and count the rows this write removes."""
    added = changed = unchanged = 0
    new_keys: list[KeyTuple] = []
    needs_rev_bump = False
    for kt, rec in plan.incoming_by_key.items():
        src_kt = plan.rekey_to_old.get(kt)
        if src_kt is not None:
            changed += 1
            needs_rev_bump = needs_rev_bump or not _same_file_bytes(plan, src_kt, rec)
        elif _is_new_key(plan, kt):
            new_keys.append(kt)
            added += 1
        elif kt in plan.unchanged_keys or plan.current_map[kt][1] == _row_hash(rec, plan.user_cols):
            unchanged += 1
        else:
            changed += 1
            needs_rev_bump = needs_rev_bump or not _same_file_bytes(plan, kt, rec)
    removed = (
        sum(1 for kt in plan.current_map if kt not in plan.incoming_by_key and kt not in plan.rekeyed_old_set)
        if plan.mode == "replace"
        else len(plan.delete_targets)
    )
    return RowCounts(added, changed, unchanged, removed, new_keys, needs_rev_bump)


def keyed_meta(
    existing: RelationDescriptor | None,
    *,
    meta_extra: Mapping[str, JsonValue] | None,
    cites: tuple[str, ...],
    saved_refs: set[str],
    mode: str,
) -> dict[str, JsonValue]:
    new_meta: dict[str, JsonValue] = dict(existing.meta) if existing is not None else {}
    if meta_extra:
        for k, v in meta_extra.items():
            if k == "bindings" and (v is None or v == {}):
                new_meta.pop("bindings", None)
            else:
                new_meta[k] = v
    if cites:
        merged_cited = _merge_cited_relations(
            existing.meta if existing is not None else None,
            saved_refs,
            replace_existing=(mode == "replace"),
        )
        if merged_cited:
            new_meta["cited_relations"] = merged_cited
        else:
            new_meta.pop("cited_relations", None)
    return new_meta


def _revised_ref(plan: KeyPlan, current_kt: KeyTuple, rec: Mapping[str, Any], rev_num: int) -> str:
    """The current `unit_ref`, kept when a file's bytes are unchanged and otherwise moved to revision `rev_num`."""
    old_ref = plan.current_map[current_kt][0]
    if not rev_num or _same_file_bytes(plan, current_kt, rec):
        return old_ref
    return f"{old_ref.rpartition('.')[0]}.{rev_num}"


def _out_rows(plan: KeyPlan, id_iter: Iterator[int], rev_num: int, part_seq: int) -> list[dict[str, Any]]:
    out_rows: list[dict[str, Any]] = []
    for kt, rec in plan.incoming_by_key.items():
        h = _row_hash(rec, plan.user_cols)
        src_kt = plan.rekey_to_old.get(kt)
        if src_kt is not None:
            out_ref = _revised_ref(plan, src_kt, rec, rev_num)
        elif _is_new_key(plan, kt):
            out_ref = f"{plan.name}:{next(id_iter)}.0"
        elif kt in plan.unchanged_keys or plan.current_map[kt][1] == h:
            if plan.mode != "replace":
                continue
            out_ref = plan.current_map[kt][0]
        else:
            out_ref = _revised_ref(plan, kt, rec, rev_num)
        out_rows.append({"unit_ref": out_ref, **rec, _ROW_HASH: h, _ROW_SEQ: part_seq, _ROW_DELETED: False})
    for kt in plan.tombstone_keys:
        out_rows.append(
            {
                "unit_ref": plan.current_map[kt][0],
                **{c: (kt[plan.key_tuple.index(c)] if c in plan.key_tuple else None) for c in plan.user_cols},
                _ROW_HASH: plan.current_map[kt][1],
                _ROW_SEQ: part_seq,
                _ROW_DELETED: True,
            }
        )
    return out_rows


def build_parts(
    core: Core,
    tx: Transaction,
    plan: KeyPlan,
    counts: RowCounts,
    *,
    existing: RelationDescriptor | None,
    schema: tuple[tuple[str, str], ...],
    has_row_mutations: bool,
    schema_changed: bool,
    max_parts: int,
    append_part: Callable[[pa.Table], str] | None = None,
) -> tuple[str, ...]:
    """Write the new part (or compact the existing ones) and return the relation's parts after this write."""
    name = plan.name
    if existing is not None and not has_row_mutations:
        if schema_changed and existing.parts:
            part_seq = next(iter(tx.allocate_ids(f"part_seq:{name}", 1)))
            return core._compact_keyed_parts(name, schema, plan.key_tuple, existing.parts, part_seq)
        return existing.parts
    if not plan.incoming_by_key and not plan.tombstone_keys and (existing is None or plan.mode == "replace"):
        return ()
    id_iter = iter(tx.allocate_ids(f"row:{name}", len(counts.new_keys)) if counts.new_keys else range(0))
    rev_num = next(iter(tx.allocate_ids("rev", 1))) if counts.needs_rev_bump else 0
    part_seq = next(iter(tx.allocate_ids(f"part_seq:{name}", 1)))
    out_rows = _out_rows(plan, id_iter, rev_num, part_seq)
    full_specs = [("unit_ref", "VARCHAR"), *schema, (_ROW_HASH, "VARCHAR"), (_ROW_SEQ, "BIGINT"), (_ROW_DELETED, "BOOLEAN")]
    table = _rows_to_arrow(name, out_rows, full_specs)
    if append_part is not None:
        part = append_part(table)
        previous = existing.parts if existing is not None and plan.mode != "replace" else ()
        return previous if previous and previous[-1] == part else (*previous, part)
    promoted = core._stage_and_promote(name, table)
    if existing is None or plan.mode == "replace":
        return (promoted,)
    new_parts = (*existing.parts, promoted)
    if len(new_parts) > max_parts:
        new_parts = core._compact_keyed_parts(name, schema, plan.key_tuple, new_parts, part_seq)
        core._discard_unpublished(promoted)
    return new_parts


_INT_KEY_TYPES = frozenset({
    "TINYINT",
    "SMALLINT",
    "INTEGER",
    "INT",
    "BIGINT",
    "HUGEINT",
    "UTINYINT",
    "USMALLINT",
    "UINTEGER",
    "UBIGINT",
})
_FLOAT_KEY_TYPES = frozenset({"FLOAT", "DOUBLE", "REAL"})


def _infer_key_type_from_rows(col: str, rows: Sequence[Mapping[str, Any]]) -> str | None:
    for r in rows:
        v = r.get(col)
        if v is None:
            continue
        if type(v) is bool:
            return "BOOLEAN"
        if type(v) is int:
            return "BIGINT"
        if type(v) is float:
            return "DOUBLE"
        if isinstance(v, str):
            return "VARCHAR"
    return None


def _coerce_key_scalar(val: Any, duck_type: str | None, *, from_string_key: bool = False) -> Any:
    if not from_string_key or not isinstance(val, str) or not duck_type:
        return val
    dt = duck_type.upper()
    if dt in _INT_KEY_TYPES:
        try:
            return int(val)
        except ValueError:
            raise LaceleafError("invalid_argument", f"expected integer key value, not {val!r}") from None
    if dt in _FLOAT_KEY_TYPES:
        try:
            out = float(val)
        except ValueError:
            raise LaceleafError("invalid_argument", f"expected numeric key value, not {val!r}") from None
        if not math.isfinite(out):
            raise LaceleafError("invalid_argument", f"expected finite numeric key value, not {val!r}")
        return out
    if dt == "BOOLEAN":
        low = val.strip().lower()
        if low == "true":
            return True
        if low == "false":
            return False
        raise LaceleafError("invalid_argument", f"expected boolean key value, not {val!r}")
    return val


def _parse_delete_keys(
    raw_keys: list[Any],
    key_tuple: tuple[str, ...],
    schema_map: Mapping[str, str],
) -> list[Any]:
    n_keys = len(key_tuple)
    out: list[Any] = []
    for item in raw_keys:
        if n_keys == 1:
            if isinstance(item, (list, dict)):
                raise LaceleafError("invalid_argument", f"delete_keys entries for single key {key_tuple[0]!r} must be scalars")
            out.append(_coerce_key_scalar(item, schema_map.get(key_tuple[0])))
        else:
            if not isinstance(item, list) or len(item) != n_keys:
                raise LaceleafError("invalid_argument", f"delete_keys entries for composite key {list(key_tuple)} must be {n_keys}-element arrays")
            if any(isinstance(v, (list, dict)) for v in item):
                raise LaceleafError("invalid_argument", "composite key elements must be scalars")
            out.append(tuple(_coerce_key_scalar(v, schema_map.get(k)) for k, v in zip(key_tuple, item, strict=True)))
    return out


def _parse_expected_key(
    raw_k: Any,
    key_tuple: tuple[str, ...],
    key_types: Sequence[str | None],
    *,
    keys_are_json_strings: bool,
) -> Any:
    n_keys = len(key_tuple)
    if n_keys == 1:
        if isinstance(raw_k, (list, dict)):
            raise LaceleafError("invalid_argument", f"expected_unit_refs key for {key_tuple[0]!r} must be a scalar")
        return _coerce_key_scalar(raw_k, key_types[0], from_string_key=keys_are_json_strings)
    parsed_parts: Any = raw_k
    if keys_are_json_strings and isinstance(raw_k, str):
        try:
            parsed_parts = json.loads(raw_k)
        except json.JSONDecodeError:
            raise LaceleafError(
                "invalid_argument",
                f"composite key {raw_k!r} in expected_unit_refs must be a JSON-encoded {n_keys}-element array",
            ) from None
    if not isinstance(parsed_parts, list) or len(parsed_parts) != n_keys:
        raise LaceleafError(
            "invalid_argument",
            f"composite key in expected_unit_refs must be a {n_keys}-element array for key {list(key_tuple)}",
        )
    if any(isinstance(v, (list, dict)) for v in parsed_parts):
        raise LaceleafError("invalid_argument", "composite key elements must be scalars")
    return tuple(
        _coerce_key_scalar(v, kt, from_string_key=False) for v, kt in zip(parsed_parts, key_types, strict=True)
    )


def _parse_expected_unit_refs(
    raw_expected: Any,
    key_tuple: tuple[str, ...],
    schema_map: Mapping[str, str],
    rows: Sequence[Mapping[str, Any]],
) -> dict[Any, str | None] | None:
    if raw_expected is None:
        return None
    key_types = [schema_map.get(k) or _infer_key_type_from_rows(k, rows) for k in key_tuple]
    if isinstance(raw_expected, dict):
        items: Iterable[tuple[Any, Any]] = raw_expected.items()
        keys_are_json_strings = True
    elif isinstance(raw_expected, list):
        if any(not isinstance(e, list) or len(e) != 2 for e in raw_expected):
            raise LaceleafError("invalid_argument", "expected_unit_refs array entries must be [key, unit_ref] pairs")
        items = [(e[0], e[1]) for e in raw_expected]
        keys_are_json_strings = False
    else:
        raise LaceleafError("invalid_argument", "expected_unit_refs must be a JSON object, list of pairs, or null")

    out: dict[Any, str | None] = {}
    for raw_k, exp_ref in items:
        if exp_ref is not None and not isinstance(exp_ref, str):
            raise LaceleafError("invalid_argument", f"expected_unit_refs values must be string or null, not {exp_ref!r}")
        coerced_k = _parse_expected_key(raw_k, key_tuple, key_types, keys_are_json_strings=keys_are_json_strings)
        if coerced_k in out:
            raise LaceleafError("invalid_argument", f"duplicate key in expected_unit_refs: {coerced_k!r}")
        out[coerced_k] = exp_ref
    return out
