"""Reviews: people's verdicts on a layer's results, kept as plain bucket tables and views.

Every judgment is one appended row of the `reviews` table, so reviewing again, or several people reviewing the
same result, never overwrites anything. A result is one input unit of a layer as one run of the tool left it
(the unit's row in `<layer>_status`, which also exists when nothing was found), or one output row of that unit.
`<layer>_reviews` is a saved view of the latest verdict per (unit, item, aspect, reviewer) and whether it still
applies to what the layer holds now (`match`):

- `current`: the unit's output and the tool version (`made_by`, `fn`, `run_sig`) are the ones reviewed.
- `carried`: a later run, but what was judged is unchanged: the unit's output for a unit review; for an item,
  the reviewed column's value when the aspect names a column, else the whole row.
- `needs_recheck`: what was judged changed.
- `gone`: the input unit no longer has a result in the layer (its source row was edited or removed).

These are ordinary tables and views, so they are published with the bucket and read the same way by SQL,
`<laceleaf-*>` components and attached buckets.
"""

from __future__ import annotations

import dataclasses
import datetime as _dt
import random
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import duckdb

from ..errors import LaceleafError
from ..schema import lit, q

if TYPE_CHECKING:
    from ..bucket import Bucket
    from ..relation import Relation
    from .run import Preview

REVIEWS = "reviews"
SAMPLES = "review_samples"
VERDICTS = ("correct", "incorrect", "uncertain", "cleared")
_REVIEW_TYPES: dict[str, Any] = {
    "review_id": int, "layer": str, "unit": str, "item": str, "item_group": str, "aspect": str, "verdict": str, "note": str,
    "reviewer": str, "seen": str, "seen_row": str, "seen_key": str, "unit_rows": int, "row_copies": int, "results_sig": str, "state": str, "made_by": str, "fn": str, "run_sig": str, "sample": str,
    "reviewed_at": str,
}
_SAMPLE_TYPES: dict[str, Any] = {"sample": str, "layer": str, "unit": str, "state": str, "population": int, "drawn_at": str}
_RESULT_STATES = "('done', 'nothing_found')"
_LIVE = ("current", "carried")


def _canon(json_expr: str) -> str:
    """One row as JSON with sorted keys and without the refs a rerun changes, the same for a layer row and a preview row."""
    return (
        "CAST(to_json(map_from_entries(list_sort(list_filter(map_entries(CAST("
        f"{json_expr} AS MAP(VARCHAR, JSON))), lambda e: e.key NOT IN ('unit_ref', 'input_unit_ref', 'key'))))) AS VARCHAR)"
    )


def _value(json_expr: str, aspect_expr: str) -> str:
    """The JSON text of one column of a row (`null` for an empty value), or NULL when the row has no such column."""
    m = f"CAST({json_expr} AS MAP(VARCHAR, JSON))"
    return f"CASE WHEN list_contains(map_keys({m}), {aspect_expr}) THEN coalesce(CAST({m}[{aspect_expr}] AS VARCHAR), 'null') END"


def _key(json_expr: str) -> str:
    """The row's `key` as JSON text, or NULL when it has none."""
    return f"nullif(CAST(CAST({json_expr} AS MAP(VARCHAR, JSON))['key'] AS VARCHAR), 'null')"


def view_name(layer: str) -> str:
    return f"{layer}_reviews"


def _now() -> str:
    return _dt.datetime.now(_dt.UTC).isoformat(timespec="microseconds")


def _check_layer(b: Bucket, layer: str) -> dict[str, str]:
    names = b.names()
    if names.get(layer) != "layer":
        raise LaceleafError("invalid_argument", f"{layer!r} is not a layer; reviews judge the results of `b.run(..., into=...)`")
    present = [n for n in (REVIEWS, SAMPLES) if n in names]
    have: dict[str, set[str]] = {n: set() for n in present}
    if present:
        for table, column in b.sql(
            "SELECT table_name, column_name FROM information_schema.columns WHERE table_name IN (SELECT unnest(?::VARCHAR[]))",
            params=[present],
        ).fetchall():
            have.setdefault(str(table), set()).add(str(column))
    for name, columns in ((REVIEWS, _REVIEW_TYPES), (SAMPLES, _SAMPLE_TYPES)):
        if name in names and not set(columns) <= have.get(name, set()):
            raise LaceleafError(
                "invalid_argument",
                f"the bucket already has a {names[name]} named {name!r} that is not laceleaf's; rename it to use reviews",
            )
    if view_name(layer) in names:
        with b.core.catalog.read() as rev:
            desc = rev.relations.get(view_name(layer))
            owner = desc.meta.get("reviews_for") if desc is not None else None
        if owner != layer:
            raise LaceleafError(
                "invalid_argument", f"{view_name(layer)!r} is already a {names[view_name(layer)]}; rename it to review {layer!r}"
            )
    try:
        b.sql(f"SELECT unit_ref, state, results_sig, made_by, fn, run_sig FROM {q(layer + '_status')} LIMIT 0")
    except LaceleafError:
        raise LaceleafError(
            "invalid_argument", f"{layer!r} is a recipe layer; reviews work on layers made by `b.run(..., into=...)` for now"
        ) from None
    return names


def _status_row(b: Bucket, layer: str, unit: str) -> tuple[str, str, str, str, str] | None:
    rows = b.sql(
        f"SELECT state, coalesce(results_sig, ''), coalesce(made_by, ''), coalesce(fn, ''), coalesce(run_sig, '') "
        f"FROM {q(layer + '_status')} "
        f"WHERE unit_ref = ? AND state IN {_RESULT_STATES}",
        params=[unit],
    ).fetchall()
    return tuple(str(v) for v in rows[0]) if rows else None  # type: ignore[return-value]


def _check_sample(b: Bucket, names: dict[str, str], layer: str, unit: str, sample: str | None) -> None:
    if sample is not None and not (
        SAMPLES in names
        and b.sql(f"SELECT 1 FROM {q(SAMPLES)} WHERE sample = ? AND layer = ? AND unit = ? LIMIT 1",
                  params=[sample, layer, unit]).fetchall()
    ):
        raise LaceleafError("invalid_argument", f"{unit!r} is not in the review sample {sample!r} of {layer!r}")


def review(
    b: Bucket,
    layer: str,
    target: str,
    verdict: str,
    *,
    aspect: str = "",
    note: str = "",
    reviewer: str = "",
    sample: str | None = None,
    reviewed_at: str | None = None,
    seen_results_sig: str | None = None,
) -> int:
    names = _check_layer(b, layer)
    if verdict not in VERDICTS:
        raise LaceleafError("invalid_argument", f"verdict must be one of {', '.join(VERDICTS)}, not {verdict!r}")
    for name, value in (("target", target), ("aspect", aspect), ("note", note), ("reviewer", reviewer)):
        if not isinstance(value, str):
            raise LaceleafError("invalid_argument", f"{name} must be a string, not {value!r}")
    for name, opt in (("sample", sample), ("reviewed_at", reviewed_at)):
        if opt is not None and not isinstance(opt, str):
            raise LaceleafError("invalid_argument", f"{name} must be a string, not {opt!r}")
    item_rows = b.sql(
        f"SELECT input_unit_ref, {_value('to_json(l)', lit(aspect))}, {_canon('to_json(l)')}, {_key('to_json(l)')} "
        f"FROM {q(layer)} l WHERE unit_ref = ?",
        params=[target],
    ).fetchall()
    seen_row = seen_key = None
    unit_rows = row_copies = 0
    if item_rows:
        unit, aspect_value, seen_row, seen_key = item_rows[0]
        item = target
        seen = aspect_value if aspect_value is not None else seen_row
        counts = b.sql(
            f"SELECT count(*), count(*) FILTER (WHERE {_canon('to_json(l)')} = ?) FROM {q(layer)} l WHERE input_unit_ref = ?",
            params=[seen_row, unit],
        ).fetchone()
        unit_rows, row_copies = (int(counts[0]), int(counts[1])) if counts else (0, 0)
    else:
        unit, item = target, ""
        seen = _unit_output(b, layer, unit)
    status = _status_row(b, layer, str(unit))
    if status is None:
        raise LaceleafError(
            "not_found",
            f"{target!r} is neither a row of {layer!r} nor an input unit with a result in {layer}_status "
            "(done and nothing_found units can be reviewed)",
        )
    _check_sample(b, names, layer, str(unit), sample)
    state, results_sig, made_by, fn, run_sig = status
    if seen_results_sig is not None and not item and seen_results_sig != results_sig:
        results_sig, seen = seen_results_sig, None  # judged elsewhere, on results this bucket no longer holds
    row = {
        "layer": layer, "unit": unit, "item": item,
        "item_group": _item_group(b, names, layer, str(unit), item, aspect, reviewer), "aspect": aspect, "verdict": verdict, "note": note,
        "reviewer": reviewer, "seen": seen, "seen_row": seen_row, "seen_key": seen_key, "unit_rows": unit_rows,
        "row_copies": row_copies, "results_sig": results_sig, "state": state, "made_by": made_by, "fn": fn,
        "run_sig": run_sig, "sample": sample, "reviewed_at": reviewed_at or _now(),
    }
    b.add_table(REVIEWS, [row], key="review_id", sequence="review_id", types=_REVIEW_TYPES)
    ensure_view(b, layer)
    got = b.sql(
        f"SELECT max(review_id) FROM {q(REVIEWS)} WHERE layer = ? AND unit = ? AND item = ? AND aspect = ? AND reviewer = ? AND reviewed_at = ?",
        params=[layer, unit, item, aspect, reviewer, row["reviewed_at"]],
    ).fetchone()
    return int(got[0]) if got and got[0] is not None else 0


def _unit_output(b: Bucket, layer: str, unit: str) -> str:
    got = b.sql(
        f"SELECT CAST(to_json(coalesce(list_sort(list({_canon('to_json(l)')})), [])) AS VARCHAR) FROM {q(layer)} l "
        "WHERE input_unit_ref = ?",
        params=[unit],
    ).fetchone()
    return str(got[0]) if got and got[0] is not None else "[]"


def ensure_view(b: Bucket, layer: str) -> None:
    """Save `<layer>_reviews` unless it is already there; it is marked so dropping the layer drops it too."""
    if view_name(layer) not in b.names():
        b.core.save_view(view_name(layer), view_sql(layer), meta_extra={"reviews_for": layer})


def _identify(rows: str, unit: str, review: str, *, ref: str, row: str = "to_json(l)") -> str:
    """SQL for the one current row of `unit` that a review's item still is, or NULL when that can't be told:
    by `key` when the layer has keys, as the only row when the unit had one row and still has one, else as the
    one row equal to the reviewed row when that row was unique. A shared value alone never decides it."""
    one = f"CASE WHEN count(*) = 1 THEN min(l.{ref}) END"
    return f"""CASE
        WHEN {review}.seen_key IS NOT NULL THEN
            (SELECT {one} FROM {rows} l WHERE l.input_unit_ref = {unit} AND {_key(row)} = {review}.seen_key)
        WHEN {review}.unit_rows = 1 THEN
            (SELECT {one} FROM {rows} l WHERE l.input_unit_ref = {unit})
        WHEN {review}.row_copies = 1 THEN
            (SELECT {one} FROM {rows} l WHERE l.input_unit_ref = {unit} AND {_canon(row)} = {review}.seen_row)
        END"""


def _located_sql(layer: str) -> str:
    """Every review of `layer` with `current_item`: the row it judged as the layer stands now, when it can be identified."""
    lay = q(layer)
    return f"""
    SELECT r.*,
           CASE WHEN r.item = '' THEN NULL
                WHEN EXISTS (SELECT 1 FROM {lay} l WHERE l.unit_ref = r.item) THEN r.item
                ELSE {_identify(lay, "r.unit", "r", ref="unit_ref")} END AS current_item
    FROM {q(REVIEWS)} r WHERE r.layer = {lit(layer)}"""


def _item_group(b: Bucket, names: dict[str, str], layer: str, unit: str, item: str, aspect: str, reviewer: str) -> str:
    """The history a new verdict on `item` continues: the group of this reviewer's review that now points at `item`."""
    if not item or REVIEWS not in names:
        return item
    got = b.sql(
        f"SELECT item_group FROM ({_located_sql(layer)}) WHERE unit = ? AND aspect = ? AND reviewer = ? "
        "AND current_item = ? ORDER BY review_id DESC LIMIT 1",
        params=[unit, aspect, reviewer, item],
    ).fetchone()
    return str(got[0]) if got else item


def view_sql(layer: str) -> str:
    """The `<layer>_reviews` view: the latest verdict per (unit, current item, aspect, reviewer) and whether it applies."""
    lay, st = q(layer), q(layer + "_status")
    live = "match IN ('current', 'carried')"
    target = "PARTITION BY unit, coalesce(current_item, item), aspect"
    return f"""
WITH located AS ({_located_sql(layer)}),
latest AS (
    SELECT * FROM located
    QUALIFY row_number() OVER (PARTITION BY unit, item_group, aspect, reviewer ORDER BY review_id DESC) = 1
),
judged AS (
    SELECT r.*, s.unit_ref IS NOT NULL AS unit_live, s.state AS now_state, coalesce(s.results_sig, '') AS now_sig,
           coalesce(s.made_by, '') AS now_made_by, coalesce(s.fn, '') AS now_fn, coalesce(s.run_sig, '') AS now_run_sig,
           (SELECT coalesce({_value('to_json(l)', 'r.aspect')}, {_canon('to_json(l)')}) = r.seen
            FROM {lay} l WHERE l.unit_ref = r.current_item) AS same_value
    FROM latest r
    LEFT JOIN (SELECT * FROM {st} WHERE state IN {_RESULT_STATES}) s ON s.unit_ref = r.unit
    WHERE r.verdict <> 'cleared'
),
matched AS (
    SELECT *,
        CASE WHEN NOT unit_live THEN 'gone'
             WHEN item <> '' AND NOT coalesce(same_value, false) THEN 'needs_recheck'
             WHEN item = '' AND now_sig <> results_sig THEN 'needs_recheck'
             WHEN now_sig = results_sig AND now_made_by = made_by AND now_fn = fn AND now_run_sig = run_sig THEN 'current'
             ELSE 'carried' END AS match
    FROM judged
)
SELECT review_id, unit, item, current_item, aspect, reviewer, verdict, note, reviewed_at, sample, match,
       now_state AS state, state AS reviewed_state, made_by AS reviewed_made_by, fn AS reviewed_fn,
       run_sig AS reviewed_run_sig,
       CASE WHEN NOT ({live}) THEN NULL
            WHEN bool_or(verdict = 'correct') FILTER (WHERE {live}) OVER ({target})
                 AND bool_or(verdict = 'incorrect') FILTER (WHERE {live}) OVER ({target})
            THEN 'disputed' ELSE verdict END AS outcome
FROM matched
"""


def sample(b: Bucket, layer: str, n: int, *, seed: int | None = None, name: str | None = None) -> str:
    names = _check_layer(b, layer)
    if type(n) is not int or n < 1:
        raise LaceleafError("invalid_argument", f"n must be a whole number of at least 1, not {n!r}")
    units = b.sql(
        f"SELECT unit_ref, state FROM {q(layer + '_status')} WHERE state IN {_RESULT_STATES} ORDER BY unit_ref"
    ).fetchall()
    if not units:
        raise LaceleafError("not_found", f"{layer!r} has no results to sample yet")
    picked = random.Random(seed).sample(units, min(n, len(units)))
    population: dict[str, int] = {}
    for _, state in units:
        population[state] = population.get(state, 0) + 1
    at = _now()
    name = name or f"{layer} {at}"
    if SAMPLES in names and b.sql(f"SELECT 1 FROM {q(SAMPLES)} WHERE sample = ? LIMIT 1", params=[name]).fetchall():
        raise LaceleafError("invalid_argument", f"a review sample named {name!r} already exists")
    b.add_table(
        SAMPLES,
        [{"sample": name, "layer": layer, "unit": u, "state": s, "population": population[s], "drawn_at": at} for u, s in picked],
        types=_SAMPLE_TYPES,
    )
    return name


_NO_REVIEWS = (
    "(SELECT NULL::VARCHAR AS unit, NULL::VARCHAR AS sample, NULL::VARCHAR AS outcome, NULL::VARCHAR AS match, "
    "NULL::VARCHAR AS reviewed_made_by, NULL::VARCHAR AS reviewed_fn, NULL::VARCHAR AS reviewed_run_sig, "
    "NULL::VARCHAR AS reviewed_state WHERE false)"
)
_EMPTY_SCORECARD = (
    "SELECT NULL::VARCHAR AS tool, NULL::VARCHAR AS fn, NULL::VARCHAR AS run_sig, NULL::VARCHAR AS state, NULL::VARCHAR AS sample, "
    "0::BIGINT AS drawn, 0::BIGINT AS population, 0::BIGINT AS reviewed, 0::BIGINT AS correct, 0::BIGINT AS incorrect, "
    "0::BIGINT AS uncertain, 0::BIGINT AS disputed, 0::BIGINT AS needs_recheck WHERE false"
)


def scorecard(b: Bucket, layer: str) -> Relation:
    names = _check_layer(b, layer)
    if REVIEWS not in names and SAMPLES not in names:
        return b.sql(_EMPTY_SCORECARD)
    v, st = (f"({view_sql(layer)})" if REVIEWS in names else _NO_REVIEWS), q(layer + "_status")
    drawn = (
        f"SELECT sample, state, any_value(population) AS population, count(*) AS drawn FROM {q(SAMPLES)} "
        f"WHERE layer = {lit(layer)} GROUP BY sample, state"
        if SAMPLES in names
        else "SELECT NULL::VARCHAR AS sample, NULL::VARCHAR AS state, 0::BIGINT AS population, 0::BIGINT AS drawn WHERE false"
    )
    live = "r.match IN ('current', 'carried')"
    return b.sql(f"""
WITH rows AS (
    SELECT r.unit, r.sample, r.outcome, {live} AS live,
           CASE WHEN {live} THEN s.made_by ELSE r.reviewed_made_by END AS made_by,
           CASE WHEN {live} THEN s.fn ELSE r.reviewed_fn END AS fn,
           CASE WHEN {live} THEN s.run_sig ELSE r.reviewed_run_sig END AS run_sig,
           CASE WHEN {live} THEN s.state ELSE r.reviewed_state END AS state
    FROM {v} r LEFT JOIN (SELECT * FROM {st} WHERE state IN {_RESULT_STATES}) s ON s.unit_ref = r.unit
),
per_unit AS (
    SELECT unit, sample, live, made_by, fn, run_sig, state,
           CASE WHEN NOT live THEN 'needs_recheck'
                WHEN bool_or(outcome = 'disputed') THEN 'disputed'
                WHEN bool_or(outcome = 'incorrect') THEN 'incorrect'
                WHEN bool_and(outcome = 'correct') THEN 'correct'
                ELSE 'uncertain' END AS verdict
    FROM rows GROUP BY unit, sample, live, made_by, fn, run_sig, state
),
drawn AS ({drawn})
SELECT p.made_by AS tool, p.fn, p.run_sig, coalesce(p.state, d.state) AS state, coalesce(p.sample, d.sample) AS sample,
       coalesce(any_value(d.drawn), 0) AS drawn, coalesce(any_value(d.population), 0) AS population,
       count(DISTINCT p.unit) FILTER (WHERE p.live) AS reviewed,
       count(DISTINCT p.unit) FILTER (WHERE p.verdict = 'correct') AS correct,
       count(DISTINCT p.unit) FILTER (WHERE p.verdict = 'incorrect') AS incorrect,
       count(DISTINCT p.unit) FILTER (WHERE p.verdict = 'uncertain') AS uncertain,
       count(DISTINCT p.unit) FILTER (WHERE p.verdict = 'disputed') AS disputed,
       count(DISTINCT p.unit) FILTER (WHERE p.verdict = 'needs_recheck') AS needs_recheck
FROM per_unit p FULL OUTER JOIN drawn d ON d.sample = p.sample AND d.state = p.state
GROUP BY ALL
ORDER BY sample NULLS FIRST, state, tool, p.fn, p.run_sig
""")


def check(b: Bucket, layer: str, preview: Preview, units: list[str]) -> list[dict[str, Any]]:
    """Each review that applies now, for a unit in `units`: is what it judged `same` or `changed` in `preview`?
    An item counts as the same only if it can be identified in the preview the way `<layer>_reviews` does."""
    names = _check_layer(b, layer)
    if REVIEWS not in names:
        return []
    reviews = b.sql(
        f"SELECT r.review_id, r.unit, r.item, r.aspect, r.reviewer, r.outcome, rv.seen, rv.seen_row, rv.seen_key, "
        f"rv.unit_rows, rv.row_copies "
        f"FROM ({view_sql(layer)}) r JOIN {q(REVIEWS)} rv USING (review_id) "
        f"WHERE r.match IN ('current', 'carried') AND r.unit IN (SELECT unnest(?::VARCHAR[])) ORDER BY r.review_id",
        params=[list(units)],
    ).fetchall()
    import pyarrow as pa

    con = duckdb.connect()
    try:
        if preview.rows:
            arrow = pa.Table.from_pylist([{k: _plain(v) for k, v in r.items()} for r in preview.rows])  # noqa: F841
            con.execute("CREATE TABLE p AS SELECT row_number() OVER () AS n, to_json(a) AS j FROM arrow a")
        else:
            con.execute("CREATE TABLE p (n BIGINT, j JSON)")
        con.execute("CREATE TABLE r (unit VARCHAR, seen_key VARCHAR, unit_rows BIGINT, row_copies BIGINT, seen_row VARCHAR)")
        con.execute("CREATE TABLE l AS SELECT n, json_extract_string(j, '$.input_unit_ref') AS input_unit_ref, j FROM p")
        out: list[dict[str, Any]] = []
        for review_id, unit, item, aspect, reviewer, outcome, seen, seen_row, seen_key, unit_rows, row_copies in reviews:
            if item == "":
                got = con.execute(
                    f"SELECT CAST(to_json(coalesce(list_sort(list({_canon('j')})), [])) AS VARCHAR) FROM l WHERE input_unit_ref = ?",
                    [unit],
                ).fetchone()
                baseline = seen if seen is not None else _unit_output(b, layer, unit)
                same = (str(got[0]) if got and got[0] is not None else "[]") == baseline
            else:
                con.execute("DELETE FROM r")
                con.execute("INSERT INTO r VALUES (?, ?, ?, ?, ?)", [unit, seen_key, unit_rows, row_copies, seen_row])
                got = con.execute(
                    f"SELECT (SELECT coalesce({_value('l2.j', lit(aspect))}, {_canon('l2.j')}) = ? FROM l l2 WHERE l2.n = ident) "
                    f"FROM (SELECT {_identify('l', 'r.unit', 'r', ref='n', row='l.j')} AS ident FROM r)",
                    [seen],
                ).fetchone()
                same = bool(got and got[0])
            out.append({"review_id": review_id, "unit": unit, "item": item, "aspect": aspect, "reviewer": reviewer,
                        "verdict": outcome, "now": "same" if same else "changed"})
        return out
    finally:
        con.close()


def _plain(value: Any) -> Any:
    """A preview value as the layer stores it: a Citation as its ref, a Point as its fields."""
    ref = getattr(value, "ref", None)
    if isinstance(ref, str) and not isinstance(value, (str, Mapping)):
        return ref
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict) and not isinstance(value, Mapping):
        return _plain(to_dict())
    if isinstance(value, list):
        return [_plain(v) for v in value]
    if isinstance(value, Mapping):
        return {k: _plain(v) for k, v in value.items()}
    return value


def reviewed_units(b: Bucket, layer: str, sample: str | None = None) -> list[str]:
    """Input units of `layer` with a review that applies now, or the units of one review sample."""
    names = _check_layer(b, layer)
    if sample is not None:
        if SAMPLES not in names:
            raise LaceleafError("not_found", f"no review sample named {sample!r}")
        rows = b.sql(f"SELECT DISTINCT unit FROM {q(SAMPLES)} WHERE sample = ? AND layer = ? ORDER BY unit",
                     params=[sample, layer]).fetchall()
        if not rows:
            raise LaceleafError("not_found", f"no review sample named {sample!r} for {layer!r}")
        return [str(r[0]) for r in rows]
    if REVIEWS not in names:
        return []
    rows = b.sql(f"SELECT DISTINCT unit FROM ({view_sql(layer)}) WHERE match IN ('current', 'carried') ORDER BY unit").fetchall()
    return [str(r[0]) for r in rows]


PATCH_FORMAT = "laceleaf-patch@2"
_EDIT_FIELDS = ("table", "key", "rows", "partial", "delete_keys", "expected_unit_refs", "reviewer", "edited_at")


def export_patch(b: Bucket, layer: str | None = None, reviewer: str | None = None) -> dict[str, Any]:
    """Each reviewer's latest verdict per (layer, unit, item group, aspect) as a `laceleaf-patch@2` dict.

    A unit review carries `expected_results_sig`, the unit's results as reviewed, so in a bucket whose tool has since
    produced different results for that unit the verdict shows as `needs_recheck`, as it would had it been made there.
    """
    entries: list[dict[str, Any]] = []
    if REVIEWS in b.names():
        where, params = [], []
        for col, value in (("layer", layer), ("reviewer", reviewer)):
            if value is not None:
                where.append(f"{col} = ?")
                params.append(value)
        rows = b.sql(
            f"SELECT layer, CASE WHEN item <> '' THEN item ELSE unit END, verdict, aspect, note, reviewer, sample, reviewed_at, "
            "CASE WHEN item = '' THEN coalesce(results_sig, '') END "
            f"FROM {q(REVIEWS)} {'WHERE ' + ' AND '.join(where) if where else ''} "
            "QUALIFY row_number() OVER (PARTITION BY layer, unit, item_group, aspect, reviewer ORDER BY review_id DESC) = 1 "
            "ORDER BY review_id",
            params=params,
        ).fetchall()
        keys = ("layer", "target", "verdict", "aspect", "note", "reviewer", "sample", "reviewed_at", "expected_results_sig")
        entries = [dict(zip(keys, r, strict=True)) for r in rows]
    return {"format": PATCH_FORMAT, "base_edition": None, "reviewer": reviewer or "", "created_at": _now(),
            "edits": [], "reviews": entries}


def _or(value: Any, default: Any) -> Any:
    """`value`, or `default` when it is missing or empty; other falsy values (0, false) stay to fail type checks."""
    return default if value is None or value == "" else value


def _scalar_key(value: Any, table: str) -> tuple[Any, ...]:
    parts = value if isinstance(value, list) else [value]
    if not all(v is None or isinstance(v, (str, int, float)) for v in parts):
        raise LaceleafError("invalid_argument", f"key values in a patch edit to {table!r} are scalars, not {value!r}")
    return tuple(parts)


def _entry(raw: object, default: str) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise LaceleafError("invalid_argument", f"each patch review is an object, not {raw!r}")
    e = {"layer": raw.get("layer"), "target": raw.get("target"), "verdict": raw.get("verdict"),
         "aspect": _or(raw.get("aspect"), ""), "note": _or(raw.get("note"), ""),
         "reviewer": _or(raw.get("reviewer"), default), "sample": raw.get("sample"),
         "reviewed_at": _or(raw.get("reviewed_at"), None), "expected_results_sig": raw.get("expected_results_sig")}
    for name in ("layer", "target"):
        if not isinstance(e[name], str) or not e[name]:
            raise LaceleafError("invalid_argument", f"a patch review needs a {name}, not {e[name]!r}")
    if e["verdict"] not in VERDICTS:
        raise LaceleafError("invalid_argument", f"verdict must be one of {', '.join(VERDICTS)}, not {e['verdict']!r}")
    for name in ("aspect", "note", "reviewer"):
        if not isinstance(e[name], str):
            raise LaceleafError("invalid_argument", f"{name} must be a string, not {e[name]!r}")
    for name in ("sample", "reviewed_at", "expected_results_sig"):
        if e[name] is not None and not isinstance(e[name], str):
            raise LaceleafError("invalid_argument", f"{name} must be a string, not {e[name]!r}")
    return e


def _check_edit_keys(e: Mapping[str, Any]) -> None:
    """Refuse an edit whose rows or delete_keys name a key twice: a collapsed edit touches each key once."""
    keys = [_scalar_key([r[k] for k in e["key"]], e["table"]) for r in e["rows"]]
    keys += [_scalar_key(k, e["table"]) for k in e["delete_keys"]]
    if len(set(keys)) != len(keys):
        raise LaceleafError("invalid_argument", f"a patch edit to {e['table']!r} names a key more than once; collapse it first")


def _edit(raw: object, default: str) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise LaceleafError("invalid_argument", f"each patch edit is an object, not {raw!r}")
    e = {name: raw.get(name) for name in _EDIT_FIELDS}
    e["rows"] = [] if e["rows"] is None else e["rows"]
    e["delete_keys"] = [] if e["delete_keys"] is None else e["delete_keys"]
    e["expected_unit_refs"] = [] if e["expected_unit_refs"] is None else e["expected_unit_refs"]
    e["reviewer"] = _or(e["reviewer"], default)
    if not isinstance(e["table"], str) or not e["table"]:
        raise LaceleafError("invalid_argument", f"a patch edit needs a table, not {e['table']!r}")
    key = e["key"]
    if isinstance(key, str):
        key = [key]
    if not isinstance(key, list) or not key or not all(isinstance(k, str) and k for k in key):
        raise LaceleafError("invalid_argument", f"a patch edit needs its key column(s), not {e['key']!r}")
    e["key"] = tuple(key)
    if not isinstance(e["rows"], list) or not all(isinstance(r, Mapping) for r in e["rows"]):
        raise LaceleafError("invalid_argument", "a patch edit's rows is a list of objects")
    if not all(k in r for r in e["rows"] for k in e["key"]):
        raise LaceleafError("invalid_argument", f"every row of a patch edit to {e['table']!r} needs its key {list(e['key'])}")
    for name in ("delete_keys", "expected_unit_refs"):
        if not isinstance(e[name], list):
            raise LaceleafError("invalid_argument", f"a patch edit's {name} is a list, not {e[name]!r}")
    _check_edit_keys(e)
    if type(e["partial"]) is not bool and e["partial"] is not None:
        raise LaceleafError("invalid_argument", f"partial must be true or false, not {e['partial']!r}")
    e["partial"] = bool(e["partial"])
    for name in ("reviewer", "edited_at"):
        if e[name] is not None and not isinstance(e[name], str):
            raise LaceleafError("invalid_argument", f"{name} must be a string, not {e[name]!r}")
    e["reviewer"] = e["reviewer"] or ""
    return e


def _same(current: Any, proposed: Any) -> bool:
    """Whether a stored value equals a value from patch JSON (where dates and times arrive as ISO strings)."""
    if isinstance(current, (_dt.datetime, _dt.date, _dt.time)) and isinstance(proposed, str):
        try:
            return current == type(current).fromisoformat(proposed.replace("Z", "+00:00"))
        except ValueError:
            return False
    if isinstance(current, Mapping) and isinstance(proposed, Mapping):
        return current.keys() == proposed.keys() and all(_same(current[k], proposed[k]) for k in current)
    if isinstance(current, (list, tuple)) and isinstance(proposed, (list, tuple)):
        return len(current) == len(proposed) and all(_same(c, v) for c, v in zip(current, proposed, strict=True))
    return bool(current == proposed)


@dataclasses.dataclass
class _Split:
    rows: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    deletes: list[Any] = dataclasses.field(default_factory=list)
    expected: dict[Any, str | None] = dataclasses.field(default_factory=dict)
    skipped: int = 0
    conflicts: list[dict[str, Any]] = dataclasses.field(default_factory=list)


def _split_keys(
    e: Mapping[str, Any],
    touched: list[tuple[Any, ...]],
    upserts: Mapping[tuple[Any, ...], dict[str, Any]],
    expected: Mapping[tuple[Any, ...], str | None],
    state: Mapping[tuple[Any, ...], tuple[str, str]],
    current: Mapping[tuple[Any, ...], dict[str, Any]],
    columns: list[str],
) -> _Split:
    """Sort an edit's keys: already at the edit's values (skipped), base row still current (clean), else a conflict."""
    out = _Split()
    for k in touched:
        plain = k[0] if len(k) == 1 else k
        proposed = upserts.get(k)
        cur_ref = state[k][0] if k in state else None
        row = current.get(k)
        if proposed is None:
            done = row is None
        else:
            done = row is not None and all(_same(row.get(c), proposed[c]) for c in proposed) and (
                e["partial"] or all(row.get(c) is None for c in columns if c not in proposed))
        if done:
            out.skipped += 1
        elif cur_ref == expected[k]:
            out.expected[plain] = cur_ref
            if proposed is None:
                out.deletes.append(plain)
            else:
                out.rows.append(proposed)
        else:
            out.conflicts.append({
                "table": e["table"], "key": plain if len(k) == 1 else list(k), "expected_unit_ref": expected[k],
                "current_unit_ref": cur_ref, "current_row": row, "proposed_row": proposed, "reviewer": e["reviewer"]})
    return out


def _apply_edit(b: Bucket, e: Mapping[str, Any], *, dry_run: bool) -> tuple[int, int, list[dict[str, Any]], list[dict[str, Any]]]:
    """Write the keys of one edit whose base row is still current; keys already at the edit's values are skipped."""
    from ..core.keyed_write import _parse_delete_keys, _parse_expected_unit_refs
    from ..core.scan import _NoOpWrite
    from ..storage.graph import WriteSummary
    from ..storage.row_types import _normalize_key

    table, key = e["table"], e["key"]
    base = {k: e[k] for k in ("table", "reviewer")}
    applied = skipped = 0
    conflicts: list[dict[str, Any]] = []
    try:
        with b.core.transaction() as tx:
            desc = tx.relations.get(table)
            if desc is not None and (desc.policy != "keyed" or desc.meta.get("internal")):
                raise LaceleafError("not_found", f"{table!r} in this bucket is not a keyed table")
            if desc is not None and tuple(desc.keys) != key:
                raise LaceleafError("invalid_argument", f"{table!r} is keyed by {list(desc.keys)}, not {list(key)}")
            schema = dict(desc.schema) if desc is not None else {}
            n = len(key)
            expected = _parse_expected_unit_refs(e["expected_unit_refs"], key, schema, e["rows"]) or {}
            expected = {_normalize_key(k, n): v for k, v in expected.items()}
            upserts = {tuple(r[k] for k in key): dict(r) for r in e["rows"]}
            deletes = [_normalize_key(k, n) for k in _parse_delete_keys(e["delete_keys"], key, schema)]
            touched = [*upserts, *deletes]
            missing = [list(k) for k in touched if k not in expected]
            if missing:
                raise LaceleafError("invalid_argument", f"expected_unit_refs has no entry for key(s) {missing} of {table!r}")
            state = b.core._current_key_state(desc) if desc is not None else {}
            current = b.core._current_rows_for_keys(desc, [k for k in touched if k in state]) if desc is not None else {}
            split = _split_keys(e, touched, upserts, expected, state, current, [c for c in schema if c not in key])
            skipped, conflicts = split.skipped, split.conflicts
            applied = len(split.rows) + len(split.deletes)
            clean_rows, clean_deletes, clean_expected = split.rows, split.deletes, split.expected
            if dry_run or not (clean_rows or clean_deletes):
                raise _NoOpWrite(WriteSummary())
            if clean_rows:
                b.core.write_keyed(table, clean_rows, keys=key, mode="append", delete_keys=clean_deletes or None,
                                   partial=e["partial"], expected_unit_refs=clean_expected, _transaction=tx)
            elif desc is not None:
                b.core.delete_rows(table, keys=clean_deletes, expected_unit_refs=clean_expected, _transaction=tx)
    except _NoOpWrite:
        pass
    except LaceleafError as err:
        if err.code not in ("not_found", "invalid_argument", "key_differs", "unknown_name"):
            raise
        return 0, 0, [base | {"error": str(err)}], []
    return applied, skipped, [], conflicts


def _already(b: Bucket, e: Mapping[str, Any]) -> bool:
    """True when `<layer>_reviews` already shows this verdict as current, this unit review was already imported as
    made against the same results, or clearing has nothing left to withdraw."""
    if view_name(e["layer"]) not in b.names():
        return bool(e["verdict"] == "cleared")
    live = b.sql(
        f"SELECT verdict, note, match FROM {q(view_name(e['layer']))} WHERE reviewer = ? AND aspect = ? "
        "AND ((item <> '' AND ? IN (item, current_item)) OR (item = '' AND unit = ?))",
        params=[e["reviewer"], e["aspect"], e["target"], e["target"]],
    ).fetchall()
    if e["verdict"] == "cleared":
        return not live
    if any((v, n, m) == (e["verdict"], e["note"], "current") for v, n, m in live):
        return True
    if e.get("expected_results_sig") is None:
        return False
    latest = b.sql(
        f"SELECT verdict, note, results_sig FROM {q(REVIEWS)} WHERE layer = ? AND unit = ? AND item = '' AND aspect = ? "
        "AND reviewer = ? ORDER BY review_id DESC LIMIT 1",
        params=[e["layer"], e["target"], e["aspect"], e["reviewer"]],
    ).fetchall()
    return bool(latest) and tuple(latest[0]) == (e["verdict"], e["note"], e["expected_results_sig"])


def _reviewable(b: Bucket, e: Mapping[str, Any]) -> None:
    """Raise the error `review()` would for an entry, without writing (for `dry_run`)."""
    names = _check_layer(b, e["layer"])
    item = b.sql(f"SELECT input_unit_ref FROM {q(e['layer'])} WHERE unit_ref = ? LIMIT 1", params=[e["target"]]).fetchall()
    unit = str(item[0][0]) if item else e["target"]
    if _status_row(b, e["layer"], unit) is None:
        raise LaceleafError("not_found", f"{e['target']!r} is neither a row of {e['layer']!r} nor an input unit with a result")
    _check_sample(b, names, e["layer"], unit, e["sample"])


def apply_patch(b: Bucket, patch: Mapping[str, Any], *, dry_run: bool = False) -> dict[str, Any]:
    """Replay a `laceleaf-patch@2` dict: its table edits first, then its verdicts.

    An edited key is written only when its row is still the one the editor saw (`expected_unit_refs`); a key whose
    row has since changed is returned in `conflicts` with both versions, and a key already holding the edit's values
    is skipped, so applying a patch twice changes nothing. With `dry_run=True` nothing is written.
    """
    if not isinstance(patch, Mapping) or patch.get("format") != PATCH_FORMAT or not isinstance(patch.get("reviews"), list):
        raise LaceleafError("invalid_argument", f"a patch is a {PATCH_FORMAT} object with a reviews list")
    raw_edits = patch.get("edits", [])
    if not isinstance(raw_edits, list):
        raise LaceleafError("invalid_argument", "a patch's edits is a list")
    default = _or(patch.get("reviewer"), "")
    if not isinstance(default, str):
        raise LaceleafError("invalid_argument", f"the patch reviewer must be a string, not {default!r}")
    edits = [_edit(raw, default) for raw in raw_edits]
    entries = [_entry(raw, default) for raw in patch["reviews"]]
    applied = skipped = 0
    unmatched: list[dict[str, Any]] = []
    conflicts: list[dict[str, Any]] = []
    for e in edits:
        a, s, u, c = _apply_edit(b, e, dry_run=dry_run)
        applied, skipped = applied + a, skipped + s
        unmatched += u
        conflicts += c
    for e in entries:
        try:
            if _already(b, e):
                skipped += 1
                continue
            if dry_run:
                _reviewable(b, e)
            else:
                review(b, e["layer"], e["target"], e["verdict"], aspect=e["aspect"], note=e["note"], reviewer=e["reviewer"],
                       sample=e["sample"], reviewed_at=e["reviewed_at"], seen_results_sig=e["expected_results_sig"])
        except LaceleafError as err:
            if err.code not in ("not_found", "invalid_argument"):
                raise
            unmatched.append({k: e[k] for k in ("layer", "target", "verdict", "aspect", "reviewer")} | {"error": str(err)})
            continue
        applied += 1
    return {"applied": applied, "skipped": skipped, "unmatched": unmatched, "conflicts": conflicts}
