"""Per-layer `accept_changes(...)`: carry forward settled results across source-version bumps."""
from __future__ import annotations

import copy
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import duckdb

from ..core.engine import Core, duckdb_ref, public_kind
from ..core.scan import _RevSnapshot
from ..errors import LaceleafError
from ..media.formats import inspect_file
from ..schema import UnitState, lit, q
from ..storage.catalog import JsonValue, RelationDescriptor, Revision, Transaction
from ..storage.refs import parse_chunk, parse_file_unit, parse_region
from ..storage.row_types import _ROW_SEQ, _entity_prefix
from ..storage.status_sql import key_col, not_removed_sql, refk_col, strip_key_col, strip_refk_col
from . import recipes
from .status import _normalize_status_page, _status_backing_name, _status_entry, _write_status_tx, per_unit_current_sql

if TYPE_CHECKING:
    from ..bucket import Bucket


@dataclass(frozen=True, slots=True)
class AcceptSummary:
    """Result of `Bucket.accept_changes(...)`."""

    layer: str
    accepted: int
    units: tuple[str, ...]
    files: tuple[str, ...]


class _NoOpAccept(Exception):
    """Aborts an accept transaction cleanly without bumping the catalog revision."""


class _RetryAcceptLock(Exception):
    """Retry locking if a recipe stage republished onto a different backing layer before locking."""


def _validate_str_filter(arg_name: str, value: str | Sequence[str] | None) -> set[str] | None:
    if value is None:
        return None
    if isinstance(value, str):
        if not value:
            raise LaceleafError("invalid_argument", f"{arg_name} must be a non-empty string or sequence of non-empty strings")
        return {value}
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        out: set[str] = set()
        for item in value:
            if not isinstance(item, str) or not item:
                raise LaceleafError(
                    "invalid_argument",
                    f"{arg_name} must be a non-empty string or sequence of non-empty strings, got {item!r}",
                )
            out.add(item)
        return out
    raise LaceleafError(
        "invalid_argument",
        f"{arg_name} must be None, a non-empty string, or a sequence of non-empty strings, not {type(value).__name__}",
    )


def _files_public_name(relations: Mapping[str, RelationDescriptor], rel_name: str, desc: RelationDescriptor) -> str | None:
    pub = desc.meta.get("public_name")
    if isinstance(pub, str) and pub in relations:
        return pub
    if rel_name.startswith("_files__"):
        candidate = rel_name[len("_files__"):]
        if candidate in relations:
            return candidate
    return None


def _resolve_file_ref(relations: Mapping[str, RelationDescriptor], unit_ref: str) -> tuple[str, str] | None:
    """Return `(backing_collection_name, file_unit_ref)` for a file/page/clip/plugin/chunk/region ref, else None."""
    chunk = parse_chunk(unit_ref)
    region = parse_region(unit_ref) if chunk is None else None
    base = chunk.parent_ref if chunk is not None else (region.parent_ref if region is not None else unit_ref)
    rel_name, sep, _ = base.partition(":")
    if not sep:
        return None
    desc = relations.get(rel_name)
    if desc is None or desc.policy != "files":
        return None
    parsed = parse_file_unit(rel_name, base)
    if parsed is None:
        return None
    return rel_name, parsed.file_ref


def _resolve_owner_ref(relations: Mapping[str, RelationDescriptor], unit_ref: str) -> tuple[str, str, int | None] | None:
    """Return `(query_relation, owner_unit_ref, parsed_page)` for looking up current source metadata."""
    chunk = parse_chunk(unit_ref)
    region = parse_region(unit_ref) if chunk is None else None
    base = chunk.parent_ref if chunk is not None else (region.parent_ref if region is not None else unit_ref)
    rel_name, sep, _ = base.partition(":")
    if not sep:
        return None
    desc = relations.get(rel_name)
    if desc is None:
        return None
    if desc.policy == "files":
        parsed = parse_file_unit(rel_name, base)
        if parsed is None:
            return None
        qrel = _files_public_name(relations, rel_name, desc) or rel_name
        eff_page = region.page if (region is not None and region.page is not None) else parsed.page
        return qrel, parsed.file_ref, eff_page
    return rel_name, base, region.page if region is not None else None


def _page_from_ref(relations: Mapping[str, RelationDescriptor], unit_ref: str) -> int | None:
    chunk = parse_chunk(unit_ref)
    region = parse_region(unit_ref) if chunk is None else None
    if region is not None and region.page is not None:
        return region.page
    base = chunk.parent_ref if chunk is not None else (region.parent_ref if region is not None else unit_ref)
    rel_name, sep, _ = base.partition(":")
    if not sep:
        return None
    desc = relations.get(rel_name)
    if desc is not None and desc.policy == "files":
        parsed = parse_file_unit(rel_name, base)
        if parsed is not None:
            return parsed.page
    return None


def _fetch_live_source_metadata(
    con: duckdb.DuckDBPyConnection,
    relations: Mapping[str, RelationDescriptor],
    unit_refs: Sequence[str],
) -> dict[str, dict[str, Any]]:
    """Fetch current `file`, `page`, `mime`, `kind` from live source relations for each candidate `new_ref`."""
    grouped: dict[str, list[tuple[str, str, int | None]]] = {}
    for uref in unit_refs:
        resolved = _resolve_owner_ref(relations, uref)
        if resolved is None:
            continue
        qrel, owner_ref, parsed_page = resolved
        grouped.setdefault(qrel, []).append((uref, owner_ref, parsed_page))

    out: dict[str, dict[str, Any]] = {}
    for qrel, items in grouped.items():
        qdesc = relations.get(qrel)
        if qdesc is None:
            continue
        avail = {c for c, _ in qdesc.schema}
        want_cols = [c for c in ("file", "page", "mime", "kind") if c in avail]
        owner_refs = list(dict.fromkeys(owner_ref for _, owner_ref, _ in items))
        rows_by_owner: dict[str, dict[str, Any]] = {}
        if want_cols and owner_refs:
            sel = ", ".join(["unit_ref", *(q(c) for c in want_cols)])
            cur = con.execute(
                f"SELECT {sel} FROM {duckdb_ref(qrel, qdesc)} WHERE unit_ref IN (SELECT unnest(?::VARCHAR[]))",
                [owner_refs],
            )
            cols = [d[0] for d in cur.description]
            for row in cur.fetchall():
                rec = dict(zip(cols, row, strict=True))
                rows_by_owner[str(rec["unit_ref"])] = rec
        for uref, owner_ref, parsed_page in items:
            rec = rows_by_owner.get(owner_ref) or {}
            out[uref] = {
                "file": rec.get("file") if isinstance(rec.get("file"), str) else None,
                "page": parsed_page if parsed_page is not None else _normalize_status_page(rec.get("page")),
                "mime": rec.get("mime") if isinstance(rec.get("mime"), str) else None,
                "kind": rec.get("kind") if isinstance(rec.get("kind"), str) else None,
            }
    return out


def _as_int(val: Any) -> int | None:
    return int(val) if isinstance(val, int) and not isinstance(val, bool) else None


def _as_float(val: Any) -> float | None:
    return float(val) if isinstance(val, (int, float)) and not isinstance(val, bool) else None


def _lookup_historical_file_record(
    core: Core,
    relations: Mapping[str, RelationDescriptor],
    col_name: str,
    old_file_ref: str,
) -> dict[str, JsonValue] | None:
    """Read historical file + probe metadata for `old_file_ref` from raw Parquet parts (or blob fallback)."""
    src_desc = relations.get(col_name)
    if src_desc is None or src_desc.policy != "files" or not src_desc.parts:
        return None
    paths = ", ".join(lit(core.data_dir / p) for p in src_desc.parts)
    with core._parquet_cursor() as con:
        cur = con.execute(
            f"SELECT * FROM read_parquet([{paths}], union_by_name = true) "
            f"WHERE unit_ref = ? ORDER BY {_ROW_SEQ} DESC LIMIT 1",
            [old_file_ref],
        )
        row = cur.fetchone()
        if row is None:
            return None
        file_rec = dict(zip([d[0] for d in cur.description], row, strict=True))

        file_name = str(file_rec["file"]) if file_rec.get("file") is not None else None
        blob = str(file_rec["blob"]) if file_rec.get("blob") is not None else None
        sha256 = str(file_rec["sha256"]) if file_rec.get("sha256") is not None else None
        kind = str(file_rec["kind"]) if file_rec.get("kind") is not None else None
        page_count = _as_int(file_rec.get("page_count"))
        duration = _as_float(file_rec.get("duration"))
        width = _as_int(file_rec.get("width"))
        height = _as_int(file_rec.get("height"))

        if kind is None and col_name.startswith("_files__") and sha256:
            probe_desc = relations.get(f"_probe__{col_name[len('_files__'):]}")
            if probe_desc is not None and probe_desc.parts:
                p_paths = ", ".join(lit(core.data_dir / p) for p in probe_desc.parts)
                keys = [f"{sha256}:{Path(file_name).suffix.lower()}", sha256] if file_name else [sha256]
                p_row = con.execute(
                    f"SELECT kind, page_count, duration, width, height "
                    f"FROM read_parquet([{p_paths}], union_by_name = true) "
                    f"WHERE input_unit_ref IN (SELECT unnest(?::VARCHAR[])) "
                    f"ORDER BY {_ROW_SEQ} DESC LIMIT 1",
                    [keys],
                ).fetchone()
                if p_row is not None:
                    kind = str(p_row[0]) if p_row[0] is not None else kind
                    page_count = _as_int(p_row[1]) if page_count is None else page_count
                    duration = _as_float(p_row[2]) if duration is None else duration
                    width = _as_int(p_row[3]) if width is None else width
                    height = _as_int(p_row[4]) if height is None else height

    if kind is None and blob:
        blob_path = core.root / "blobs" / blob
        if blob_path.is_file():
            probed = inspect_file(blob_path, file_name or blob)
            kind = probed.kind
            page_count = probed.page_count if page_count is None else page_count
            duration = probed.duration if duration is None else duration
            width = probed.width if width is None else width
            height = probed.height if height is None else height

    out: dict[str, JsonValue] = {
        "collection": col_name,
        "file": file_name,
        "blob": blob,
        "sha256": sha256,
        "kind": kind,
        "page_count": page_count,
        "duration": duration,
        "width": width,
        "height": height,
    }
    for extra_key in ("parent", "first_page", "cite"):
        val = file_rec.get(extra_key)
        if val is not None:
            out[extra_key] = val
    return out


def _live_entities_by_collection(
    core: Core,
    relations: Mapping[str, RelationDescriptor],
    revision: int,
    cols: Iterable[str],
) -> dict[str, set[str]]:
    """Return live entity prefixes (`_entity_prefix(unit_ref)`) currently present in each file collection."""
    valid_cols = sorted(
        {col for col in cols if col and col in relations and relations[col].policy == "files"}
    )
    if not valid_cols:
        return {}
    snap = _RevSnapshot(revision, relations, uncommitted=True)
    live: dict[str, set[str]] = {}
    with core._read_cursor(snap, targets=valid_cols) as con:
        for col in valid_cols:
            desc = relations[col]
            rows = con.execute(f"SELECT unit_ref FROM {duckdb_ref(col, desc)}").fetchall()
            live[col] = {_entity_prefix(str(r[0])) for r in rows if r[0] is not None}
    return live


def _prune_accepted_sources_dict(
    core: Core,
    relations: Mapping[str, RelationDescriptor],
    revision: int,
    raw_accepted: Mapping[str, Any],
    *,
    reprocessed_entities: set[str] | None = None,
) -> dict[str, JsonValue]:
    """Prune accepted_sources entries whose source entity was deleted or whose units were freshly reprocessed.

    Entities that are currently `out_of_date` (for instance a sibling file edited to `.2` while another file is
    accepted first) retain their historical metadata so a subsequent `accept_changes()` can still carry them forward;
    read-time citation lookup independently gates visibility on exact `accepted_as` liveness.
    """
    reproc = reprocessed_entities if reprocessed_entities is not None else set()
    cols_to_check: set[str] = set()
    for rec in raw_accepted.values():
        if not isinstance(rec, Mapping):
            continue
        col = rec.get("collection")
        acc_as = rec.get("accepted_as")
        if isinstance(col, str) and isinstance(acc_as, str) and col and acc_as:
            cols_to_check.add(col)
    live_entities_by_col = _live_entities_by_collection(core, relations, revision, cols_to_check)

    pruned: dict[str, JsonValue] = {}
    for old_file_ref, rec in raw_accepted.items():
        if not isinstance(rec, Mapping):
            continue
        col = rec.get("collection")
        acc_as = rec.get("accepted_as")
        if not isinstance(col, str) or not isinstance(acc_as, str):
            continue
        if _entity_prefix(acc_as) not in live_entities_by_col.get(col, ()):
            continue
        raw_units = rec.get("accepted_units")
        if isinstance(raw_units, list):
            kept_units: list[JsonValue] = [
                u_str
                for u_str in sorted(
                    dict.fromkeys(
                        str(u)
                        for u in raw_units
                        if isinstance(u, str) and _entity_prefix(u) not in reproc
                    )
                )
            ]
            if not kept_units:
                continue
            new_rec: dict[str, JsonValue] = {**dict(rec), "accepted_units": kept_units}
        else:
            if _entity_prefix(acc_as) in reproc:
                continue
            new_rec = dict(rec)
        pruned[str(old_file_ref)] = new_rec
    return pruned


def _prune_accepted_sources_tx(
    core: Core,
    tx: Transaction,
    target_desc: RelationDescriptor,
    reprocessed_refs: Iterable[str],
) -> RelationDescriptor:
    """Prune `target_desc.meta['accepted_sources']` after a fresh run commits `reprocessed_refs`."""
    raw_accepted = target_desc.meta.get("accepted_sources")
    if not isinstance(raw_accepted, Mapping) or not raw_accepted:
        return target_desc
    reprocessed_entities = {_entity_prefix(str(u)) for u in reprocessed_refs}
    pruned = _prune_accepted_sources_dict(
        core,
        tx.relations,
        tx.revision,
        raw_accepted,
        reprocessed_entities=reprocessed_entities,
    )
    if pruned == dict(raw_accepted):
        return target_desc
    new_meta = dict(target_desc.meta)
    if pruned:
        new_meta["accepted_sources"] = pruned
    else:
        new_meta.pop("accepted_sources", None)
    updated = replace(target_desc, meta=new_meta)
    tx.set_relation(updated)
    return updated


def _recompute_source_sig(old_source_sig: Any, cur_mime: str | None, cur_kind: str | None) -> str | None:
    if not isinstance(old_source_sig, str):
        return None
    if old_source_sig.startswith("f:"):
        _, sep, suffix = old_source_sig.partition("|p:")
        rebuilt = f"f:{cur_mime or ''}|{cur_kind or ''}"
        return f"{rebuilt}|p:{suffix}" if sep else rebuilt
    return old_source_sig


def _resolve_target_layer(
    bucket: Bucket,
    tx: Revision,
    layer: str,
) -> tuple[str, RelationDescriptor, RelationDescriptor, recipes.Ctx | None, list[str]]:
    """Resolve `layer` (direct derived layer or refreshed recipe stage) and validate eligibility."""
    rels = tx.relations
    desc = rels.get(layer)
    if desc is None or public_kind(desc) is None:
        available = sorted(name for name, d in rels.items() if public_kind(d) == "layer")
        avail_msg = f"; available layers: {available}" if available else "; no derived layers exist in this bucket"
        raise LaceleafError("unknown_name", f"there is no layer named {layer!r} in this bucket{avail_msg}")

    ctx: recipes.Ctx | None = None
    proj_files: list[str] = []
    if "stage" in desc.meta:
        stage = desc.meta.get("stage")
        if not isinstance(stage, list) or len(stage) != 2:
            raise LaceleafError("invalid_argument", f"{layer!r} is not a valid recipe stage")
        ns, local = str(stage[0]), str(stage[1])
        ctx = recipes.Ctx(bucket, tx)
        made = recipes.shown(ctx, ns, local)
        cur = recipes.layer(ctx, ns, local)
        if made is None:
            raise LaceleafError(
                "invalid_argument",
                f"recipe stage {layer!r} has not been refreshed yet; refresh it before accepting changes",
            )
        if made != cur:
            raise LaceleafError(
                "invalid_argument",
                f"recipe stage {layer!r} was redefined or is held at an earlier layer; refresh it before accepting changes",
            )
        proj_files = recipes.project_files(ctx, ns)
        target = made
    else:
        target = layer

    target_desc = rels.get(target)
    if target_desc is None or target_desc.policy != "derived":
        raise LaceleafError("invalid_argument", f"{layer!r} is not a derived layer")
    if target_desc.meta.get("selection"):
        raise LaceleafError(
            "invalid_argument",
            f"accept_changes() does not support selection or grouped layer {layer!r}",
        )
    backing_desc = rels.get(_status_backing_name(target))
    if backing_desc is None:
        raise LaceleafError("invalid_argument", f"{layer!r} has no per-unit status table")
    return target, target_desc, backing_desc, ctx, proj_files


def _candidate_targets(
    rels: Mapping[str, RelationDescriptor],
    backing: str,
    source_list: Sequence[str],
    proj_files: Sequence[str],
) -> list[str] | None:
    if proj_files:
        return None
    target_set: list[str] = [backing]
    for src in source_list:
        if src in rels:
            target_set.append(src)
            sdesc = rels[src]
            if sdesc.policy == "files" and (pub := _files_public_name(rels, src, sdesc)) is not None:
                target_set.append(pub)
    return list(dict.fromkeys(target_set))


def _match_source_bumps(
    prior_status: Mapping[str, dict[str, Any]],
    cur_refs: Sequence[str],
) -> list[tuple[str, str, dict[str, Any]]]:
    best_settled: dict[str, tuple[str, dict[str, Any]]] = {}
    for old_ref, rec in prior_status.items():
        if rec.get("state") not in (UnitState.DONE, UnitState.NOTHING_FOUND) or rec.get("live") is None:
            continue
        ent = _entity_prefix(old_ref)
        prev = best_settled.get(ent)
        if prev is None or int(rec.get("seq") or 0) >= int(prev[1].get("seq") or 0):
            best_settled[ent] = (old_ref, rec)

    candidates: list[tuple[str, str, dict[str, Any]]] = []
    for new_ref in cur_refs:
        existing_new = prior_status.get(new_ref)
        if (
            existing_new is not None
            and existing_new.get("state") in (UnitState.DONE, UnitState.NOTHING_FOUND)
            and existing_new.get("live") is not None
        ):
            continue
        matched = best_settled.get(_entity_prefix(new_ref))
        if matched is not None and matched[0] != new_ref:
            candidates.append((matched[0], new_ref, matched[1]))
    return candidates


def _filter_candidates(
    candidates: Sequence[tuple[str, str, dict[str, Any]]],
    live_meta: Mapping[str, dict[str, Any]],
    *,
    file_filter: set[str] | None,
    unit_filter: set[str] | None,
) -> list[tuple[str, str, dict[str, Any], dict[str, Any]]]:
    selected: list[tuple[str, str, dict[str, Any], dict[str, Any]]] = []
    for old_ref, new_ref, old_row in candidates:
        meta = live_meta.get(new_ref) or {}
        cur_file = meta.get("file") if isinstance(meta.get("file"), str) else None
        old_file = old_row.get("file") if isinstance(old_row.get("file"), str) else None
        ent = _entity_prefix(new_ref)
        if file_filter is not None and cur_file not in file_filter and old_file not in file_filter:
            continue
        if unit_filter is not None and new_ref not in unit_filter and old_ref not in unit_filter and ent not in unit_filter:
            continue
        selected.append((old_ref, new_ref, old_row, meta))
    return selected


def _select_eligible_units(
    core: Core,
    tx: Transaction,
    target: str,
    target_desc: RelationDescriptor,
    *,
    ctx: recipes.Ctx | None,
    proj_files: Sequence[str],
    file_filter: set[str] | None,
    unit_filter: set[str] | None,
) -> list[tuple[str, str, dict[str, Any], dict[str, Any]]]:
    """Find `out_of_date` source-version-bumped units matching project scope and caller filters."""
    rels = tx.relations
    raw_sources = target_desc.meta.get("sources")
    source_list = [str(s) for s in raw_sources if isinstance(s, str)] if isinstance(raw_sources, list) else []
    cur_sql = per_unit_current_sql(rels, source_list, "_active") if source_list else None
    if cur_sql is None:
        return []

    backing = _status_backing_name(target)
    snap = _RevSnapshot(tx.revision, rels, uncommitted=True)
    read_targets = _candidate_targets(rels, backing, source_list, proj_files)

    with core._read_cursor(snap, targets=read_targets) as con:
        st_cur = con.execute(f"SELECT * FROM main.{q(backing)}")
        st_cols = [d[0] for d in st_cur.description]
        prior_status = {
            str(r["input_unit_ref"]): r
            for r in (dict(zip(st_cols, row, strict=True)) for row in st_cur.fetchall())
            if r.get("input_unit_ref") is not None
        }
        cur_rows = con.execute(
            f"WITH _active AS MATERIALIZED ("
            f"SELECT * FROM main.{q(backing)} WHERE {not_removed_sql()}"
            f") {cur_sql}"
        ).fetchall()
        cur_refs = sorted({str(r[0]) for r in cur_rows if r[0] is not None})
        candidates = _match_source_bumps(prior_status, cur_refs)
        if not candidates:
            return []

        if proj_files and ctx is not None:
            vals_sql = ", ".join(f"({lit(new_ref)})" for _, new_ref, _ in candidates)
            conds = [recipes._files_condition(ctx, f_sql, "u.input_unit_ref", [target]) for f_sql in proj_files]
            allowed_rows = con.execute(
                f"SELECT u.input_unit_ref FROM (VALUES {vals_sql}) u(input_unit_ref) WHERE {' AND '.join(conds)}"
            ).fetchall()
            allowed_new = {str(r[0]) for r in allowed_rows if r[0] is not None}
            candidates = [c for c in candidates if c[1] in allowed_new]
            if not candidates:
                return []

        live_meta = _fetch_live_source_metadata(con, rels, [new_ref for _, new_ref, _ in candidates])

    return _filter_candidates(candidates, live_meta, file_filter=file_filter, unit_filter=unit_filter)


def _build_updated_accepted_sources(
    core: Core,
    tx: Transaction,
    target_desc: RelationDescriptor,
    selected: Sequence[tuple[str, str, dict[str, Any], dict[str, Any]]],
) -> dict[str, JsonValue]:
    """Build and prune `accepted_sources` metadata, advancing chained entries across repeated acceptances."""
    rels = tx.relations
    existing_acc = target_desc.meta.get("accepted_sources")
    acc_map: dict[str, dict[str, Any]] = (
        {
            str(k): copy.deepcopy(dict(v))
            for k, v in existing_acc.items()
            if isinstance(v, Mapping)
        }
        if isinstance(existing_acc, Mapping)
        else {}
    )

    for old_ref, new_ref, _, _ in selected:
        old_fr = _resolve_file_ref(rels, old_ref)
        new_fr = _resolve_file_ref(rels, new_ref)
        if old_fr is None or new_fr is None:
            continue
        col_name, old_file_ref = old_fr
        _, new_file_ref = new_fr

        for hist_rec in acc_map.values():
            if hist_rec.get("accepted_as") == old_file_ref:
                hist_rec["accepted_as"] = new_file_ref
                raw_u = hist_rec.get("accepted_units")
                if isinstance(raw_u, list):
                    updated_u = [new_ref if u == old_ref else u for u in raw_u]
                    if new_ref not in updated_u:
                        updated_u.append(new_ref)
                    hist_rec["accepted_units"] = sorted(dict.fromkeys(updated_u))

        if old_file_ref in acc_map:
            acc_map[old_file_ref]["accepted_as"] = new_file_ref
            raw_u = acc_map[old_file_ref].get("accepted_units")
            units_list = list(raw_u) if isinstance(raw_u, list) else []
            if new_ref not in units_list:
                units_list.append(new_ref)
            acc_map[old_file_ref]["accepted_units"] = sorted(dict.fromkeys(units_list))
        else:
            hist = _lookup_historical_file_record(core, rels, col_name, old_file_ref)
            if hist is not None:
                hist["accepted_as"] = new_file_ref
                hist["accepted_units"] = [new_ref]
                acc_map[old_file_ref] = hist

    return _prune_accepted_sources_dict(core, rels, tx.revision, acc_map) if acc_map else {}


def _build_accepted_status_entries(
    relations: Mapping[str, RelationDescriptor],
    selected: Sequence[tuple[str, str, dict[str, Any], dict[str, Any]]],
    *,
    gk_cols: Sequence[tuple[str, str]],
    rk_cols: Sequence[tuple[str, str]],
    reason: str | None,
) -> tuple[list[dict[str, Any]], tuple[str, ...], tuple[str, ...]]:
    """Build carried-forward `_status__<target>` entries preserving exact tool/recipe/using metadata."""
    entries: list[dict[str, Any]] = []
    accepted_units: list[str] = []
    accepted_files: set[str] = set()
    for old_ref, new_ref, old_row, meta in selected:
        cur_file = meta.get("file") if isinstance(meta.get("file"), str) else None
        old_file = old_row.get("file") if isinstance(old_row.get("file"), str) else None
        eff_file = cur_file if cur_file is not None else old_file
        cur_page = meta.get("page")
        if cur_page is None:
            cur_page = _page_from_ref(relations, new_ref)
        if cur_page is None:
            cur_page = _normalize_status_page(old_row.get("page"))
        cur_mime = meta.get("mime") if isinstance(meta.get("mime"), str) else None
        cur_kind = meta.get("kind") if isinstance(meta.get("kind"), str) else None
        old_state = str(old_row["state"])
        msg = f"accepted from {old_ref}" + (f": {reason}" if reason else "")
        extra_vals = {
            **{key_col(k): old_row.get(key_col(k)) for k, _ in gk_cols},
            **{refk_col(k): old_row.get(refk_col(k)) for k, _ in rk_cols},
        }
        entries.append(
            _status_entry(
                input_unit_ref=new_ref,
                state=old_state,
                last_attempt=old_state,
                made_by=str(old_row["made_by"]),
                fn=old_row.get("fn"),
                recipe_sig=old_row.get("recipe_sig"),
                run_sig=old_row.get("run_sig"),
                settings=old_row.get("settings"),
                using_sig=old_row.get("using_sig"),
                results_sig=old_row.get("results_sig"),
                ran_at=old_row.get("ran_at"),
                message=msg,
                code=old_row.get("code"),
                tokens_in=old_row.get("tokens_in"),
                tokens_out=old_row.get("tokens_out"),
                cost=old_row.get("cost"),
                model=old_row.get("model"),
                file=eff_file,
                page=cur_page,
                source_sig=_recompute_source_sig(old_row.get("_laceleaf_source_sig"), cur_mime, cur_kind),
                extra=extra_vals,
            )
        )
        accepted_units.append(new_ref)
        if eff_file is not None:
            accepted_files.add(eff_file)
    return entries, tuple(accepted_units), tuple(sorted(accepted_files))


def accept_changes(
    bucket: Bucket,
    layer: str,
    *,
    files: str | Sequence[str] | None = None,
    units: str | Sequence[str] | None = None,
    reason: str | None = None,
) -> AcceptSummary:
    """Accept source-version bumps on a single derived layer (or recipe stage) without re-running tools."""
    bucket.writable()
    if not isinstance(layer, str) or not layer:
        raise LaceleafError("invalid_argument", f"layer must be a non-empty string, not {layer!r}")
    file_filter = _validate_str_filter("files", files)
    unit_filter = _validate_str_filter("units", units)
    if reason is not None and not isinstance(reason, str):
        raise LaceleafError("invalid_argument", f"reason must be a string or None, not {type(reason).__name__}")

    core = bucket.core
    summary = AcceptSummary(layer=layer, accepted=0, units=(), files=())

    for _ in range(3):
        with core._read_rev() as rev:  # type: ignore[no-untyped-call]
            lock_target, _, _, _, _ = _resolve_target_layer(bucket, rev, layer)
        with core.catalog.worker_lock(layer=lock_target):
            try:
                with core.transaction() as tx:
                    target, target_desc, backing_desc, ctx, proj_files = _resolve_target_layer(bucket, tx, layer)
                    if target.lower() != lock_target.lower():
                        raise _RetryAcceptLock
                    selected = _select_eligible_units(
                        core,
                        tx,
                        target,
                        target_desc,
                        ctx=ctx,
                        proj_files=proj_files,
                        file_filter=file_filter,
                        unit_filter=unit_filter,
                    )
                    if not selected:
                        raise _NoOpAccept

                    pruned_acc = _build_updated_accepted_sources(core, tx, target_desc, selected)
                    old_to_new = {old_ref: new_ref for old_ref, new_ref, _, _ in selected}
                    updated_desc = core.write_accepted_derived_tx(
                        tx,
                        target,
                        old_to_new,
                        accepted_sources=pruned_acc or None,
                    )

                    gk_cols = tuple((k, t) for c, t in backing_desc.schema if (k := strip_key_col(c)) is not None)
                    rk_cols = tuple((k, t) for c, t in backing_desc.schema if (k := strip_refk_col(c)) is not None)
                    raw_using = updated_desc.meta.get("using_layers")
                    eff_using_layers = tuple(str(u) for u in raw_using) if isinstance(raw_using, list) else ()

                    status_entries, accepted_units, accepted_files = _build_accepted_status_entries(
                        tx.relations,
                        selected,
                        gk_cols=gk_cols,
                        rk_cols=rk_cols,
                        reason=reason,
                    )
                    _write_status_tx(
                        core,
                        tx,
                        target,
                        status_entries,
                        reset=False,
                        target_meta=updated_desc.meta,
                        group_key_columns=gk_cols,
                        ref_key_columns=rk_cols,
                        using_layers=eff_using_layers,
                    )
                    summary = AcceptSummary(
                        layer=layer,
                        accepted=len(selected),
                        units=accepted_units,
                        files=accepted_files,
                    )
            except _RetryAcceptLock:
                continue
            except _NoOpAccept:
                return summary
            break
    else:
        raise LaceleafError("layer_changed", f"target layer for {layer!r} changed repeatedly during accept_changes")

    bucket._release_cached_handles(drop_warm_conn=True)
    return summary
