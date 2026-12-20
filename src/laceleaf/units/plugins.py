"""Extensible location and file-unit plugin registries for laceleaf."""
from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from ..errors import LaceleafError

_KIND_RE: re.Pattern[str] = re.compile(r"^[a-z][a-z0-9_]*$")
_UNIT_ID_RE: re.Pattern[str] = re.compile(r"^[^\s#.]+$")


@dataclass(frozen=True, slots=True)
class OpaqueLocation:
    """Preserved location record returned when a bucket is read without the defining location plugin."""

    kind: str
    version: int
    payload: dict[str, Any]


@dataclass(frozen=True, slots=True)
class LocationSpec:
    """Registration descriptor for one citation location kind."""

    kind: str
    cls: type[Any]
    version: int
    to_record: Callable[[Any], Mapping[str, Any]]
    from_record: Callable[[Mapping[str, Any], int], Any]
    readable_against: Callable[[Any, Mapping[str, Any], bool], bool] | None = None
    builtin: bool = False
    supported_versions: frozenset[int] = field(default=frozenset())

    def __post_init__(self) -> None:
        if not self.supported_versions:
            object.__setattr__(self, "supported_versions", frozenset((self.version,)))


@dataclass(frozen=True, slots=True)
class UnitAdapter:
    """Registration descriptor for a file-format plugin that splits files into addressable units."""

    kind: str
    suffixes: frozenset[str]
    enumerate_file: Callable[[Path], Sequence[tuple[str, Mapping[str, Any]]]]


_LOCATIONS_BY_KIND: dict[str, LocationSpec] = {}
_LOCATIONS_BY_TYPE: dict[type[Any], LocationSpec] = {}

_UNIT_ADAPTERS: dict[str, UnitAdapter] = {}


def _validate_kind(kind: object, label: str) -> str:
    if not isinstance(kind, str) or not _KIND_RE.match(kind):
        raise LaceleafError("invalid_argument", f"{label} must match ^[a-z][a-z0-9_]*$, not {kind!r}")
    return kind


def validate_unit_id(unit_id: object) -> str:
    if not isinstance(unit_id, str) or not _UNIT_ID_RE.match(unit_id):
        raise LaceleafError(
            "invalid_argument",
            f"plugin unit_id must be non-empty text without whitespace, '#' or '.', not {unit_id!r}",
        )
    return unit_id


def _check_str_keys(value: Any, path: str = "payload") -> None:
    if isinstance(value, Mapping):
        for k, v in value.items():
            if not isinstance(k, str):
                raise LaceleafError("citation_mismatch", f"{path} keys must be strings, not {k!r}")
            _check_str_keys(v, f"{path}.{k}")
    elif isinstance(value, (list, tuple)):
        for idx, item in enumerate(value):
            _check_str_keys(item, f"{path}[{idx}]")


def canonical_json(data: Mapping[str, Any], label: str = "payload") -> str:
    """Validate and dump a mapping as canonical UTF-8 JSON with sorted keys and finite numbers."""
    if not isinstance(data, Mapping):
        raise LaceleafError("citation_mismatch", f"{label} must be a dict mapping")
    _check_str_keys(data, label)
    try:
        return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise LaceleafError("citation_mismatch", f"{label} is not valid JSON: {exc}") from None


def register_location(
    cls: type[Any],
    *,
    kind: str | None = None,
    version: int | None = None,
    versions: Sequence[int] | None = None,
    to_record: Callable[[Any], Mapping[str, Any]] | None = None,
    from_record: Callable[[Mapping[str, Any], int], Any] | None = None,
    readable_against: Callable[[Any, Mapping[str, Any], bool], bool] | None = None,
) -> None:
    """Register a citation location class for storage, liveness validation, and `.read()` round-tripping."""
    if not isinstance(cls, type):
        raise LaceleafError("invalid_argument", f"location class must be a type, not {cls!r}")
    resolved_kind = _validate_kind(kind if kind is not None else getattr(cls, "kind", None), "location kind")
    raw_version = version if version is not None else getattr(cls, "version", 1)
    if type(raw_version) is not int or raw_version < 1:
        raise LaceleafError("invalid_argument", f"location version must be a positive integer, not {raw_version!r}")
    raw_versions = versions if versions is not None else getattr(cls, "versions", None)
    if raw_versions is None:
        resolved_versions = frozenset((raw_version,))
    else:
        if isinstance(raw_versions, (str, bytes, bytearray)) or not isinstance(raw_versions, Sequence) or not raw_versions:
            raise LaceleafError("invalid_argument", "location versions must be a non-empty sequence of positive integers")
        for v in raw_versions:
            if type(v) is not int or v < 1:
                raise LaceleafError(
                    "invalid_argument", f"location versions must contain positive integers, not {v!r}"
                )
        resolved_versions = frozenset(raw_versions)
        if raw_version not in resolved_versions:
            raise LaceleafError(
                "invalid_argument",
                f"location version {raw_version} must be included in versions {sorted(resolved_versions)}",
            )
    resolved_to = to_record or getattr(cls, "to_record", None)
    resolved_from = from_record or getattr(cls, "from_record", None)
    resolved_check = readable_against if readable_against is not None else getattr(cls, "readable_against", None)
    if not callable(resolved_to):
        raise LaceleafError("invalid_argument", f"location {resolved_kind!r} must provide callable to_record")
    if not callable(resolved_from):
        raise LaceleafError("invalid_argument", f"location {resolved_kind!r} must provide callable from_record")
    if resolved_check is not None and not callable(resolved_check):
        raise LaceleafError("invalid_argument", f"location {resolved_kind!r} readable_against must be callable")
    _register_spec(
        LocationSpec(
            resolved_kind,
            cls,
            raw_version,
            resolved_to,
            resolved_from,
            resolved_check,
            supported_versions=resolved_versions,
        )
    )


def _register_spec(spec: LocationSpec) -> None:
    old = _LOCATIONS_BY_KIND.get(spec.kind)
    prior_type = _LOCATIONS_BY_TYPE.get(spec.cls)
    if old is not None and old.builtin:
        raise LaceleafError("invalid_argument", f"built-in location kind {spec.kind!r} cannot be overwritten")
    if prior_type is not None and prior_type.builtin:
        raise LaceleafError("invalid_argument", f"built-in location {spec.cls.__name__} cannot be overwritten")
    if old is not None and _LOCATIONS_BY_TYPE.get(old.cls) is old:
        del _LOCATIONS_BY_TYPE[old.cls]
    _LOCATIONS_BY_KIND[spec.kind] = spec
    _LOCATIONS_BY_TYPE[spec.cls] = spec


def unregister_location(kind: str) -> None:
    """Unregister a plugin location kind (built-in location kinds cannot be unregistered)."""
    spec = _LOCATIONS_BY_KIND.get(kind)
    if spec is not None and spec.builtin:
        raise LaceleafError("invalid_argument", f"built-in location kind {kind!r} cannot be unregistered")
    if spec is not None:
        del _LOCATIONS_BY_KIND[kind]
        if _LOCATIONS_BY_TYPE.get(spec.cls) is spec:
            del _LOCATIONS_BY_TYPE[spec.cls]


def location_spec_for_instance(location: Any) -> LocationSpec | None:
    return _LOCATIONS_BY_TYPE.get(type(location))


def location_spec_for_kind(kind: str) -> LocationSpec | None:
    return _LOCATIONS_BY_KIND.get(kind)


def is_valid_location(location: Any) -> bool:
    if isinstance(location, OpaqueLocation):
        return True
    return location_spec_for_instance(location) is not None


def location_kind_of(location: Any) -> str:
    if isinstance(location, OpaqueLocation):
        return location.kind
    spec = location_spec_for_instance(location)
    if spec is None:
        raise LaceleafError("citation_mismatch", f"unregistered citation location {type(location).__name__}")
    return spec.kind


def serialize_location(location: Any) -> tuple[str, int, str]:
    """Serialize any registered or opaque location into `(kind, version, canonical_json)`."""
    if isinstance(location, OpaqueLocation):
        return location.kind, location.version, canonical_json(location.payload, "location")
    spec = location_spec_for_instance(location)
    if spec is None:
        raise LaceleafError("citation_mismatch", f"unsupported citation location {type(location).__name__}")
    raw = spec.to_record(location)
    return spec.kind, spec.version, canonical_json(raw, f"{spec.kind} location")


def _decode_registered_location(
    spec: LocationSpec,
    data: dict[str, Any],
    version: int,
    unit: Mapping[str, Any],
    is_files: bool,
) -> tuple[Any | None, Literal["registered", "invalid_payload", "bounds_failed"]]:
    try:
        loc = spec.from_record(data, version)
        if not isinstance(loc, spec.cls):
            return None, "invalid_payload"
    except Exception:
        return None, "invalid_payload"
    if spec.readable_against is not None:
        try:
            if not spec.readable_against(loc, unit, is_files):
                return None, "bounds_failed"
        except Exception:
            return None, "bounds_failed"
    return loc, "registered"


def deserialize_location(
    kind: str,
    version: int,
    payload_json: str,
    *,
    unit: Mapping[str, Any],
    is_files: bool,
) -> tuple[Any | None, Literal["registered", "opaque", "invalid_payload", "bounds_failed"]]:
    """Deserialize a stored location record.

    Returns `(location_or_None, status)`:
    - Unregistered kind or unsupported version: returns `(OpaqueLocation(kind, version, data), "opaque")`
      so buckets stay readable across plugin upgrades and downgrades.
    - Registered kind with supported version: validates via `from_record` (`"invalid_payload"` on error)
      and optional `readable_against` (`"bounds_failed"` on False/error); returns `(loc, "registered")` on success.
    """
    try:
        ver = int(version)
        data = json.loads(payload_json)
    except (TypeError, ValueError):
        return None, "invalid_payload"
    if not isinstance(data, dict):
        return None, "invalid_payload"
    spec = location_spec_for_kind(kind)
    if spec is None or ver not in spec.supported_versions:
        return OpaqueLocation(kind=kind, version=ver, payload=data), "opaque"
    return _decode_registered_location(spec, data, ver, unit, is_files)


def register_unit_adapter(
    kind: str,
    *,
    suffixes: Sequence[str],
    enumerate_file: Callable[[Path], Sequence[tuple[str, Mapping[str, Any]]]],
) -> None:
    """Register a file-format adapter that splits matching files into addressable versioned units."""
    resolved_kind = _validate_kind(kind, "unit adapter kind")
    if isinstance(suffixes, (str, bytes, bytearray)) or not suffixes:
        raise LaceleafError("invalid_argument", "suffixes must be a non-empty sequence of file extensions")
    norm_suffixes: set[str] = set()
    for raw in suffixes:
        if not isinstance(raw, str) or not raw.strip():
            raise LaceleafError("invalid_argument", f"invalid suffix {raw!r}")
        ext = raw.strip().lower()
        norm_suffixes.add(ext if ext.startswith(".") else "." + ext)
    if not callable(enumerate_file):
        raise LaceleafError("invalid_argument", "enumerate_file must be callable")
    _UNIT_ADAPTERS[resolved_kind] = UnitAdapter(resolved_kind, frozenset(norm_suffixes), enumerate_file)


def unregister_unit_adapter(kind: str) -> None:
    """Remove a registered unit adapter, if present."""
    _UNIT_ADAPTERS.pop(kind, None)


def get_unit_adapter(kind: str) -> UnitAdapter | None:
    return _UNIT_ADAPTERS.get(kind)


def enumerate_unique_units(adapter: UnitAdapter, blob_path: Path) -> dict[str, dict[str, Any]]:
    """Enumerate sub-units from `blob_path`, rejecting duplicate unit_ids within one file/kind."""
    index: dict[str, dict[str, Any]] = {}
    for raw_uid, raw_attrs in adapter.enumerate_file(blob_path):
        uid = validate_unit_id(raw_uid)
        if uid in index:
            raise LaceleafError(
                "duplicate_key",
                f"unit adapter {adapter.kind!r} emitted duplicate unit_id {uid!r} in {blob_path.name}",
            )
        index[uid] = dict(raw_attrs)
    return index

