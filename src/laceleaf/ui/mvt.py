"""Minimal stdlib-only Mapbox Vector Tile (MVT 2.1) point encoder and Slippy-map math."""
from __future__ import annotations

import math
import struct
from collections.abc import Mapping, Sequence
from typing import Any

TILE_EXTENT = 4096
MAX_MERCATOR_LAT = 85.0511287798066
_INT64_MIN = -(1 << 63)
_INT64_MAX = (1 << 63) - 1


def tile_bounds(z: int, x: int, y: int) -> tuple[float, float, float, float]:
    """Return `(min_lon, min_lat, max_lon, max_lat)` in WGS84 degrees for Web Mercator tile `(z, x, y)`."""
    n = float(1 << z)
    min_lon = (x / n) * 360.0 - 180.0
    max_lon = ((x + 1) / n) * 360.0 - 180.0
    max_lat = math.degrees(math.atan(math.sinh(math.pi * (1.0 - 2.0 * y / n))))
    min_lat = math.degrees(math.atan(math.sinh(math.pi * (1.0 - 2.0 * (y + 1) / n))))
    return min_lon, min_lat, max_lon, max_lat


def lonlat_to_tile_xy(lon: float, lat: float, z: int, x: int, y: int, extent: int = TILE_EXTENT) -> tuple[int, int]:
    """Project WGS84 `(lon, lat)` to integer tile coordinates `(px, py)` in `[0..extent]`."""
    n = float(1 << z)
    fx = ((lon + 180.0) / 360.0) * n - x
    clamped_lat = max(-MAX_MERCATOR_LAT, min(MAX_MERCATOR_LAT, lat))
    lat_rad = math.radians(clamped_lat)
    fy = (1.0 - math.asinh(math.tan(lat_rad)) / math.pi) * 0.5 * n - y
    return int(round(fx * extent)), int(round(fy * extent))


def _varint(value: int) -> bytes:
    if value < 0:
        value &= 0xFFFFFFFFFFFFFFFF
    out = bytearray()
    while value > 0x7F:
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    out.append(value)
    return bytes(out)


def _zigzag(value: int) -> int:
    return (value << 1) ^ (value >> 63)


def _bytes_field(tag: int, payload: bytes) -> bytes:
    return _varint(tag) + _varint(len(payload)) + payload


def _encode_value(val: Any) -> bytes | None:
    if val is None:
        return None
    if isinstance(val, bool):
        return b"\x38" + (b"\x01" if val else b"\x00")
    if isinstance(val, int):
        if _INT64_MIN <= val <= _INT64_MAX:
            return b"\x30" + _varint(_zigzag(val))
        return _bytes_field(0x0A, str(val).encode("utf-8"))
    if isinstance(val, float):
        if not math.isfinite(val):
            return None
        return b"\x19" + struct.pack("<d", val)
    return _bytes_field(0x0A, str(val).encode("utf-8"))


def encode_point_layer(
    layer_name: str,
    features: Sequence[tuple[int, int, Mapping[str, Any]]],
    *,
    extent: int = TILE_EXTENT,
) -> bytes:
    """Encode `(px, py, props)` point tuples into a single-layer MVT 2.1 protobuf payload."""
    if not features:
        return b""

    keys: list[str] = []
    key_idx: dict[str, int] = {}
    values: list[bytes] = []
    val_idx: dict[bytes, int] = {}
    feat_chunks: list[bytes] = []

    for feat_id, (px, py, props) in enumerate(features, start=1):
        tags_buf = bytearray()
        for k, v in props.items():
            enc = _encode_value(v)
            if enc is None:
                continue
            ki = key_idx.get(k)
            if ki is None:
                ki = len(keys)
                key_idx[k] = ki
                keys.append(k)
            vi = val_idx.get(enc)
            if vi is None:
                vi = len(values)
                val_idx[enc] = vi
                values.append(enc)
            tags_buf.extend(_varint(ki))
            tags_buf.extend(_varint(vi))

        # CommandInteger: MoveTo (id=1, count=1) => (1 & 7) | (1 << 3) == 9
        geom = _varint(9) + _varint(_zigzag(int(px))) + _varint(_zigzag(int(py)))
        f = bytearray()
        f.extend(b"\x08" + _varint(feat_id))
        if tags_buf:
            f.extend(_bytes_field(0x12, bytes(tags_buf)))
        f.extend(b"\x18\x01")  # GeomType.POINT = 1
        f.extend(_bytes_field(0x22, geom))
        feat_chunks.append(_bytes_field(0x12, bytes(f)))

    layer = bytearray()
    layer.extend(b"\x78\x02")  # version = 2
    layer.extend(_bytes_field(0x0A, layer_name.encode("utf-8")))
    for chunk in feat_chunks:
        layer.extend(chunk)
    for k in keys:
        layer.extend(_bytes_field(0x1A, k.encode("utf-8")))
    for v_enc in values:
        layer.extend(_bytes_field(0x22, v_enc))
    layer.extend(b"\x28" + _varint(extent))  # extent = 4096

    return _bytes_field(0x1A, bytes(layer))
