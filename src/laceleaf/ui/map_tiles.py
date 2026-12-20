"""DuckDB point-tile metadata, MVT tile builder, and shared-coordinate pagination for `laceleaf.ui`."""
from __future__ import annotations

import contextlib
import hashlib
import json
import math
import re
import secrets
import threading
import weakref
from collections import OrderedDict
from collections.abc import Iterable, Mapping, Sequence, Set
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ..errors import LaceleafError
from ..schema import LAYER_FIXED, POINT_DUCK_TYPE, canonical_duck_type, q
from .mvt import encode_point_layer, lonlat_to_tile_xy, tile_bounds

if TYPE_CHECKING:
    from ..bucket import Bucket

_TILE_CACHE_MAX = 512
_TILE_EXACT_ZOOM = 13
_TILE_EXACT_LIMIT = 2000
_TILE_GRID_CELLS = 32
_MAX_POINTS_LIMIT = 500

_LABEL_SKIP_COLS = frozenset({
    *LAYER_FIXED,
    "lat",
    "lon",
    "geocode_status",
    "source_ref",
})
_LABEL_PREF_RE = re.compile(r"address|name|title|label|vendor|file", re.IGNORECASE)


@dataclass(frozen=True)
class _GeoSpec:
    lat_expr: str
    lon_expr: str
    point_col: str | None
    lat_col: str | None
    lon_col: str | None
    cache_tag: str
    skip_cols: frozenset[str]

    @property
    def valid_coord_expr(self) -> str:
        return (
            f"{self.lat_expr} IS NOT NULL AND {self.lon_expr} IS NOT NULL "
            f"AND isfinite({self.lat_expr}) AND isfinite({self.lon_expr}) "
            f"AND {self.lat_expr} BETWEEN -90 AND 90 AND {self.lon_expr} BETWEEN -180 AND 180"
        )


def _is_point_type(duck_type: str) -> bool:
    with contextlib.suppress(LaceleafError):
        return canonical_duck_type(duck_type) == POINT_DUCK_TYPE
    return False


class _BucketTileState:
    __slots__ = ("instance_token", "lock", "cache")

    def __init__(self) -> None:
        self.instance_token = secrets.token_hex(8)
        self.lock = threading.Lock()
        self.cache: OrderedDict[tuple[int, str, int, int, int, str, str, str], bytes] = OrderedDict()


_STATES_LOCK = threading.Lock()
_BUCKET_STATES: weakref.WeakKeyDictionary[Bucket, _BucketTileState] = weakref.WeakKeyDictionary()


def _tile_state(bucket: Bucket) -> _BucketTileState:
    with _STATES_LOCK:
        st = _BUCKET_STATES.get(bucket)
        if st is None:
            st = _BucketTileState()
            _BUCKET_STATES[bucket] = st
        return st


def _head_revision(bucket: Bucket) -> int | None:
    with contextlib.suppress(Exception):
        rev = getattr(bucket, "revision", None)
        if isinstance(rev, int):
            return rev
        return int(bucket.catalog.head_revision())
    return None


def _clean_source_sql(source_sql: str | None) -> str | None:
    if source_sql is None:
        return None
    cleaned = source_sql.strip().rstrip(";").strip()
    if not cleaned:
        raise LaceleafError("invalid_argument", "source_sql must be non-empty")
    return cleaned


def _from_source(name: str, clean_sql: str | None) -> str:
    if clean_sql is None:
        return q(name)
    return f"(\n{clean_sql}\n) AS _laceleaf_map_src"


def _filter_cache_tag(clean_sql: str | None, source_params: Sequence[Any], filter_key: str | None) -> str:
    if clean_sql is None:
        return ""
    payload = json.dumps(
        [clean_sql, list(source_params), filter_key or ""],
        default=lambda v: {"__py__": type(v).__qualname__, "repr": repr(v)},
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def _tile_version(state: _BucketTileState, rev: int | None, filter_tag: str) -> str:
    base = f"{state.instance_token}-{rev}" if rev is not None else state.instance_token
    return f"{base}-{filter_tag}" if filter_tag else base


def pick_label_col(
    cols: Sequence[str],
    requested: str | None = None,
    *,
    skip_cols: Set[str] = frozenset(),
) -> str:
    if requested and requested in cols:
        return requested
    skip = _LABEL_SKIP_COLS | skip_cols
    user = [c for c in cols if c not in skip and not c.startswith("_") and not c.endswith("_cite")]
    for c in user:
        if _LABEL_PREF_RE.search(c):
            return c
    return user[0] if user else (cols[0] if cols else "lat")


def pick_key_col(key_columns: Sequence[str], cols: Sequence[str]) -> str:
    for k in key_columns:
        if k in cols:
            return k
    if "unit_ref" in cols:
        return "unit_ref"
    return cols[0] if cols else "lat"


def _geo_relation_info(
    bucket: Bucket,
    name: str,
    label_col: str | None = None,
    point_col: str | None = None,
) -> tuple[list[str], list[str], str, int | None, _GeoSpec]:
    names = bucket.names()
    if name not in names:
        raise LaceleafError("unknown_name", f"unknown table: {name!r}")
    rel = bucket[name]
    cols = list(rel.columns)
    rel_types = {c: str(t) for c, t in zip(cols, rel.types, strict=True)}
    point_cols = [c for c in cols if _is_point_type(rel_types[c])]
    bindings = bucket.bindings(name)

    def _validate_point_col(col: str, source: str) -> str:
        if col not in cols:
            raise LaceleafError("invalid_argument", f"table {name!r} has no column {col!r} ({source})")
        if not _is_point_type(rel_types[col]):
            raise LaceleafError(
                "invalid_argument",
                f"column {col!r} on table {name!r} is {rel_types[col]}, expected Point ({POINT_DUCK_TYPE})",
            )
        return col

    if label_col is None and isinstance(bindings.get("label"), str) and bindings["label"] in cols:
        label_col = bindings["label"]

    chosen_point: str | None = None
    if point_col is not None:
        chosen_point = _validate_point_col(point_col, "point")
    else:
        raw_point = bindings.get("point")
        if isinstance(raw_point, str):
            chosen_point = _validate_point_col(raw_point, "bindings.point")
        elif isinstance(raw_point, Mapping) and isinstance(raw_point.get("column"), str):
            chosen_point = _validate_point_col(raw_point["column"], "bindings.point")
        else:
            for b_val in bindings.values():
                if (
                    isinstance(b_val, Mapping)
                    and b_val.get("kind") in ("geo", "point")
                    and isinstance(b_val.get("column"), str)
                ):
                    chosen_point = _validate_point_col(b_val["column"], f"bindings.{b_val['kind']}")
                    break
        if chosen_point is None:
            if len(point_cols) == 1:
                chosen_point = point_cols[0]
            elif len(point_cols) > 1:
                raise LaceleafError(
                    "invalid_argument",
                    f"table {name!r} has multiple Point columns ({', '.join(point_cols)}); specify point= or set bindings",
                )

    if chosen_point is not None:
        q_pt = q(chosen_point)
        geo = _GeoSpec(
            lat_expr=f"TRY_CAST(struct_extract({q_pt}, 'lat') AS DOUBLE)",
            lon_expr=f"TRY_CAST(struct_extract({q_pt}, 'lon') AS DOUBLE)",
            point_col=chosen_point,
            lat_col=None,
            lon_col=None,
            cache_tag=f"pt:{chosen_point}",
            skip_cols=frozenset(point_cols),
        )
    elif "lat" in cols and "lon" in cols:
        geo = _GeoSpec(
            lat_expr='TRY_CAST("lat" AS DOUBLE)',
            lon_expr='TRY_CAST("lon" AS DOUBLE)',
            point_col=None,
            lat_col="lat",
            lon_col="lon",
            cache_tag="ll:lat:lon",
            skip_cols=frozenset((*point_cols, "lat", "lon")),
        )
    else:
        raise LaceleafError("invalid_argument", f"table {name!r} has no Point column or lat/lon columns")

    key_cols = list(rel.key_columns)
    return cols, key_cols, pick_label_col(cols, label_col, skip_cols=geo.skip_cols), _head_revision(bucket), geo


def map_meta(
    bucket: Bucket,
    name: str,
    *,
    label_col: str | None = None,
    point_col: str | None = None,
    source_sql: str | None = None,
    source_params: Iterable[Any] = (),
    filter_key: str | None = None,
) -> dict[str, Any]:
    """Return summary counts, bounds, top 20 exact locations, and per-instance revision token."""
    clean_sql = _clean_source_sql(source_sql)
    base_params = list(source_params) if clean_sql is not None else []
    filter_tag = _filter_cache_tag(clean_sql, base_params, filter_key)
    state = _tile_state(bucket)
    cols, key_cols, resolved_label, _, geo = _geo_relation_info(bucket, name, label_col, point_col)
    q_tbl = q(name)
    from_sql = _from_source(name, clean_sql)
    q_lbl = q(resolved_label)
    lat_expr = geo.lat_expr
    lon_expr = geo.lon_expr
    valid_expr = geo.valid_coord_expr
    sr = bucket.sql(
        f"""SELECT count(*) AS total_rows,
                   count(*) FILTER (WHERE {valid_expr}) AS mapped_rows,
                   count(DISTINCT (round({lat_expr}, 6), round({lon_expr}, 6)))
                       FILTER (WHERE {valid_expr}) AS unique_locs,
                   min({lat_expr}) FILTER (WHERE {valid_expr}) AS min_lat,
                   max({lat_expr}) FILTER (WHERE {valid_expr}) AS max_lat,
                   min({lon_expr}) FILTER (WHERE {valid_expr}) AS min_lon,
                   max({lon_expr}) FILTER (WHERE {valid_expr}) AS max_lon
            FROM {from_sql}""",
        params=base_params or None,
    ).fetchone()
    total_rows = int(sr[0] or 0) if sr else 0
    mapped_rows = int(sr[1] or 0) if sr else 0
    unique_locs = int(sr[2] or 0) if sr else 0
    if clean_sql is None:
        unfiltered_total_rows = total_rows
        unfiltered_mapped_rows = mapped_rows
    else:
        unfiltered_row = bucket.sql(
            f"SELECT count(*), count(*) FILTER (WHERE {valid_expr}) FROM {q_tbl}"
        ).fetchone()
        unfiltered_total_rows = int(unfiltered_row[0] or 0) if unfiltered_row else 0
        unfiltered_mapped_rows = int(unfiltered_row[1] or 0) if unfiltered_row else 0
    bounds = None
    if sr and sr[3] is not None and sr[4] is not None and sr[5] is not None and sr[6] is not None:
        bounds = {
            "min_lat": float(sr[3]),
            "max_lat": float(sr[4]),
            "min_lon": float(sr[5]),
            "max_lon": float(sr[6]),
        }
    top_rows = bucket.sql(
        f"""SELECT round({lat_expr}, 6) AS lat, round({lon_expr}, 6) AS lon,
                   count(*) AS point_count,
                   min(CAST({q_lbl} AS VARCHAR)) AS label
            FROM {from_sql}
            WHERE {valid_expr}
            GROUP BY 1, 2
            ORDER BY point_count DESC, lat, lon
            LIMIT 20""",
        params=base_params or None,
    ).fetchall()
    top_locations = [
        {
            "lat": float(r[0]),
            "lon": float(r[1]),
            "point_count": int(r[2] or 1),
            "label": "" if r[3] is None else str(r[3]),
        }
        for r in top_rows
    ]
    rev = _head_revision(bucket)
    tile_version = _tile_version(state, rev, filter_tag)
    return {
        "table": name,
        "point_col": geo.point_col,
        "label_col": resolved_label,
        "key_col": pick_key_col(key_cols, cols),
        "total_rows": total_rows,
        "mapped_rows": mapped_rows,
        "unfiltered_total_rows": unfiltered_total_rows,
        "unfiltered_mapped_rows": unfiltered_mapped_rows,
        "filtered": clean_sql is not None,
        "unique_locations": unique_locs,
        "bounds": bounds,
        "top_locations": top_locations,
        "tile_version": tile_version,
    }


def map_tile(
    bucket: Bucket,
    name: str,
    z: int,
    x: int,
    y: int,
    *,
    label_col: str | None = None,
    point_col: str | None = None,
    requested_version: str | None = None,
    source_sql: str | None = None,
    source_params: Iterable[Any] = (),
    filter_key: str | None = None,
) -> tuple[bytes, bool]:
    """Build an MVT 2.1 point tile for `(z, x, y)`, returning `(mvt_bytes, can_cache_immutable)`."""
    if not (0 <= z <= 22):
        raise LaceleafError("invalid_argument", "tile zoom out of range")
    n_tiles = 1 << z
    if not (0 <= x < n_tiles and 0 <= y < n_tiles):
        raise LaceleafError("invalid_argument", "tile coordinate out of range")

    clean_sql = _clean_source_sql(source_sql)
    base_params = list(source_params) if clean_sql is not None else []
    filter_tag = _filter_cache_tag(clean_sql, base_params, filter_key)
    state = _tile_state(bucket)
    _, _, resolved_label, rev_before, geo = _geo_relation_info(bucket, name, label_col, point_col)
    cache_key = (
        (rev_before, name, z, x, y, resolved_label, geo.cache_tag, filter_tag)
        if rev_before is not None
        else None
    )
    expected_version = _tile_version(state, rev_before, filter_tag)
    if cache_key is not None:
        with state.lock:
            cached = state.cache.get(cache_key)
            if cached is not None:
                state.cache.move_to_end(cache_key)
                rev_now = _head_revision(bucket)
                immutable = rev_now == rev_before and requested_version == expected_version
                return cached, immutable

    min_lon, min_lat, max_lon, max_lat = tile_bounds(z, x, y)
    lon_hi_op = "<=" if x == n_tiles - 1 else "<"
    lat_lo_op = ">=" if y == n_tiles - 1 else ">"
    q_min_lat = -90.0 if y == n_tiles - 1 else min_lat
    q_max_lat = 90.0 if y == 0 else max_lat
    from_sql = _from_source(name, clean_sql)
    q_lbl = q(resolved_label)
    lat_expr = geo.lat_expr
    lon_expr = geo.lon_expr
    valid_expr = geo.valid_coord_expr
    tile_where = (
        f"{valid_expr} "
        f"AND {lon_expr} >= ? AND {lon_expr} {lon_hi_op} ? "
        f"AND {lat_expr} {lat_lo_op} ? AND {lat_expr} <= ?"
    )
    bbox_params = [min_lon, max_lon, q_min_lat, q_max_lat]

    features: list[tuple[int, int, dict[str, Any]]] = []
    exact_rows = None
    if z >= _TILE_EXACT_ZOOM:
        exact_rows = bucket.sql(
            f"""SELECT round({lat_expr}, 6) AS lat, round({lon_expr}, 6) AS lon,
                       count(*) AS point_count,
                       min(CAST({q_lbl} AS VARCHAR)) AS label
                FROM {from_sql}
                WHERE {tile_where}
                GROUP BY 1, 2
                ORDER BY point_count DESC, lat, lon
                LIMIT {_TILE_EXACT_LIMIT + 1}""",
            params=[*base_params, *bbox_params],
        ).fetchall()
        if len(exact_rows) > _TILE_EXACT_LIMIT:
            exact_rows = None

    if exact_rows is not None:
        for r in exact_rows:
            lat_v, lon_v = float(r[0]), float(r[1])
            px, py = lonlat_to_tile_xy(lon_v, lat_v, z, x, y)
            features.append((
                px,
                py,
                {
                    "lat": lat_v,
                    "lon": lon_v,
                    "point_count": int(r[2] or 1),
                    "loc_count": 1,
                    "is_bin": False,
                    "label": "" if r[3] is None else str(r[3])[:160],
                },
            ))
    else:
        step_lat = max((max_lat - min_lat) / _TILE_GRID_CELLS, 1e-6)
        step_lon = max((max_lon - min_lon) / _TILE_GRID_CELLS, 1e-6)
        max_cell = _TILE_GRID_CELLS - 1
        # Clamp grid indices into 0..31 so outer tile edges (e.g. lon=180) and polar points never spill into cell 32.
        # Use DuckDB min(round(..., 6)) for single-location keys so rounding matches shared-point lookup exactly.
        grid_rows = bucket.sql(
            f"""SELECT avg({lat_expr}) AS lat, avg({lon_expr}) AS lon,
                       count(*) AS point_count,
                       count(DISTINCT (round({lat_expr}, 6), round({lon_expr}, 6))) AS loc_count,
                       min(CAST({q_lbl} AS VARCHAR)) AS label,
                       min({lat_expr}) AS min_lat, max({lat_expr}) AS max_lat,
                       min({lon_expr}) AS min_lon, max({lon_expr}) AS max_lon,
                       min(round({lat_expr}, 6)) AS single_lat,
                       min(round({lon_expr}, 6)) AS single_lon
                FROM {from_sql}
                WHERE {tile_where}
                GROUP BY GREATEST(0, LEAST({max_cell}, CAST(floor(({lat_expr} - ?) / ?) AS INTEGER))),
                         GREATEST(0, LEAST({max_cell}, CAST(floor(({lon_expr} - ?) / ?) AS INTEGER)))
                ORDER BY point_count DESC""",
            params=[*base_params, *bbox_params, min_lat, step_lat, min_lon, step_lon],
        ).fetchall()
        for r in grid_rows:
            loc_count = int(r[3] or 1)
            lbl = "" if r[4] is None else str(r[4])[:160]
            if loc_count == 1:
                lat_v = float(r[9])
                lon_v = float(r[10])
                px, py = lonlat_to_tile_xy(lon_v, lat_v, z, x, y)
                features.append((
                    px,
                    py,
                    {
                        "lat": lat_v,
                        "lon": lon_v,
                        "point_count": int(r[2] or 1),
                        "loc_count": 1,
                        "is_bin": False,
                        "label": lbl,
                    },
                ))
            else:
                lat_v, lon_v = float(r[0]), float(r[1])
                px, py = lonlat_to_tile_xy(lon_v, lat_v, z, x, y)
                features.append((
                    px,
                    py,
                    {
                        "lat": lat_v,
                        "lon": lon_v,
                        "point_count": int(r[2] or 1),
                        "loc_count": loc_count,
                        "is_bin": True,
                        "min_lat": float(r[5]),
                        "max_lat": float(r[6]),
                        "min_lon": float(r[7]),
                        "max_lon": float(r[8]),
                        "label": lbl,
                    },
                ))

    payload = encode_point_layer("points", features)
    immutable = False
    if cache_key is not None:
        with state.lock:
            rev_after = _head_revision(bucket)
            if rev_after == rev_before:
                state.cache[cache_key] = payload
                state.cache.move_to_end(cache_key)
                while len(state.cache) > _TILE_CACHE_MAX:
                    state.cache.popitem(last=False)
                immutable = requested_version == expected_version
    return payload, immutable


def map_points(
    bucket: Bucket,
    name: str,
    lat: float,
    lon: float,
    *,
    offset: int = 0,
    limit: int = 100,
    label_col: str | None = None,
    point_col: str | None = None,
    source_sql: str | None = None,
    source_params: Iterable[Any] = (),
    filter_key: str | None = None,
) -> dict[str, Any]:
    """Return a paged slice of rows sharing `round(lat, 6) = lat` and `round(lon, 6) = lon`."""
    del filter_key
    if not (math.isfinite(lat) and math.isfinite(lon) and -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        raise LaceleafError("invalid_argument", "lat/lon must be finite coordinates in range")
    clean_sql = _clean_source_sql(source_sql)
    base_params = list(source_params) if clean_sql is not None else []
    clean_offset = max(0, int(offset))
    clean_limit = max(1, min(_MAX_POINTS_LIMIT, int(limit)))
    cols, key_cols, resolved_label, _, geo = _geo_relation_info(bucket, name, label_col, point_col)
    key_col = pick_key_col(key_cols, cols)
    order_cols = [k for k in key_cols if k in cols]
    if "unit_ref" in cols and "unit_ref" not in order_cols:
        order_cols.append("unit_ref")
    if not order_cols:
        order_cols = list(cols)
    order_sql = ", ".join(f"{q(c)} NULLS LAST" for c in order_cols)
    from_sql = _from_source(name, clean_sql)
    where = f"{geo.valid_coord_expr} AND round({geo.lat_expr}, 6) = ? AND round({geo.lon_expr}, 6) = ?"
    count_row = bucket.sql(
        f"SELECT count(*) FROM {from_sql} WHERE {where}",
        params=[*base_params, lat, lon],
    ).fetchone()
    total_rows = int(count_row[0] or 0) if count_row else 0
    rows = bucket.sql(
        f"SELECT * FROM {from_sql} WHERE {where} ORDER BY {order_sql} LIMIT ? OFFSET ?",
        params=[*base_params, lat, lon, clean_limit, clean_offset],
    ).to_records(citations=False)
    return {
        "table": name,
        "key_col": key_col,
        "label_col": resolved_label,
        "lat": lat,
        "lon": lon,
        "offset": clean_offset,
        "limit": clean_limit,
        "total_rows": total_rows,
        "rows": rows,
    }
