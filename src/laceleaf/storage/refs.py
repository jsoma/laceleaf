"""Unit-reference and citation-reference grammar, SQL helpers, and clip window math."""
import re
from typing import NamedTuple

MAX_STEP_US: int = 1 << 62
# The entity of a file: a number for an added file; for a made document its result's hash, with an occurrence
# number when a whole-set tool gave the same slot twice.
ENTITY_RE: str = "[0-9a-f]+(?:_[0-9]+)?"
COLLECTION_NAME_RE: str = r"[A-Za-z_][A-Za-z0-9_]*(?:[.][A-Za-z_][A-Za-z0-9_]*)*"
# A unit of a file collection: the file, one of its pages, or one of its clips (index and step in microseconds).
# {0} is the collection's name; a made collection's is <layer>.<column>.
FILE_UNIT: str = r"^({0}:" + ENTITY_RE + r")(?:p([1-9][0-9]*)|c(0|[1-9][0-9]*)u([1-9][0-9]*))?[.]([0-9a-f]+)$"
# Positive canonical integers only (no leading zeros, no float/exponent spellings).
CLIP_UNIT: str = r"^({0}:" + ENTITY_RE + r")c(0|[1-9][0-9]*)u([1-9][0-9]*)[.]([0-9a-f]+)$"
# A chunk: the code-point window [start, end) of one text field of a parent unit (a text file, or a table or layer
# row) whose unit_ref is <entity>.<version>: <entity>~<field>:<start>-<end>.<version>.
FIELD_RE: str = r"[A-Za-z_][A-Za-z0-9_]*"
CHUNK_UNIT: str = r"^({0}:" + ENTITY_RE + r")~(" + FIELD_RE + r"):(0|[1-9][0-9]*)-([1-9][0-9]*)[.]([0-9a-f]+)$"
# A plugin sub-unit of a file collection: <collection>:<entity>@<kind>:<unit_id>.<version>
PLUGIN_UNIT: str = r"^({0}:" + ENTITY_RE + r")@([a-z][a-z0-9_]*):([^\s#.]+)[.]([0-9a-f]+)$"
# A unit a saved row defines over a file: a fixed template region on a file/page (<file_entity>^p<page>_<box12>.<ver>
# or <file_entity>^i_<box12>.<ver>), a saved region row (<row_entity>^r.<ver>) or a saved time-range row, a clip
# (<row_entity>^t.<ver>).
REGION_UNIT: str = r"^({0}:" + ENTITY_RE + r")\^(r|t|(?:p([1-9][0-9]*)|i)_([0-9a-f]{{12}}))[.]([0-9a-f]+)$"
# The part of a unit_ref before its last dot. The name of a made collection (<layer>.<column>) has a dot of its own.
ENTITY_SQL: str = "left({0}, length({0}) - length(split_part({0}, '.', -1)) - 1)"
# Lowercased filename extension expression for a file row aliased as `f`.
FILE_SUFFIX_SQL: str = "lower(regexp_extract(split_part(f.file, '/', -1), '(?s)^.+(\\.[^.]+)$', 1))"


def owner_ref_sql(ref: str) -> str:
    """SQL expression resolving a page, clip, plugin unit, chunk, region, or plain row `unit_ref` to its owning row `unit_ref`."""
    return (
        f"CASE WHEN contains({ref}, '@') THEN split_part({ref}, '@', 1) || '.' || split_part({ref}, '.', -1) "
        f"ELSE coalesce(file_ref(coalesce(chunk_parent({ref}), region_parent({ref}), {ref})), "
        f"chunk_parent({ref}), region_parent({ref}), {ref}) END"
    )

# The shape of every citation reference: a unit_ref, then a built-in span (s-e, or s1-e1,s2-e2 for pieces)/file/time/bbox
# or plugin k:<kind>:<hash12>.
CITE_REF: re.Pattern[str] = re.compile(
    r"^[A-Za-z_][\w.]*:[^#\s]+\.\w+#(file(?:~[0-9a-f]{8})?|(.+:)?\d+-\d+(?:,\d+-\d+)*(?:~[0-9a-f]{8})?|[tb]:[^#\s]+:[0-9a-f]{12}|k:[a-z][a-z0-9_]*:[0-9a-f]{12})$"
)


class FileUnit(NamedTuple):
    file_ref: str
    page: int | None
    clip: int | None
    step_us: int | None
    plugin_kind: str | None = None
    plugin_id: str | None = None


def page_ref(file_ref: str, number: int) -> str:
    """Build a page unit_ref from a file unit_ref and 1-based page number."""
    entity, _, version = file_ref.rpartition(".")
    return f"{entity}p{number}.{version}"


def plugin_unit_ref(file_ref: str, kind: str, unit_id: str) -> str:
    """Build a plugin sub-unit ref from a file unit_ref, adapter kind, and unit_id."""
    entity, _, version = file_ref.rpartition(".")
    return f"{entity}@{kind}:{unit_id}.{version}"


class ChunkUnit(NamedTuple):
    parent_ref: str
    field: str
    start: int
    end: int


def parse_chunk(unit_ref: str) -> ChunkUnit | None:
    """Parse a chunk ref of any relation, or return None."""
    match = re.match(CHUNK_UNIT.format(COLLECTION_NAME_RE), unit_ref)
    if match is None:
        return None
    return ChunkUnit(f"{match[1]}.{match[5]}", match[2], int(match[3]), int(match[4]))


class RegionUnit(NamedTuple):
    parent_ref: str
    tag: str
    page: int | None
    box_hash: str | None


def region_unit_ref(parent_ref: str, *, page: int | None = None, box_hash: str | None = None, tag: str = "r") -> str:
    """Build a region unit_ref from its parent unit_ref and optional template page/box_hash; `tag="t"` makes the
    clip a saved time-range row defines."""
    entity, _, version = parent_ref.rpartition(".")
    if box_hash is None:
        return f"{entity}^{tag}.{version}"
    prefix = f"p{page}" if page is not None else "i"
    return f"{entity}^{prefix}_{box_hash}.{version}"


def parse_region(unit_ref: str) -> RegionUnit | None:
    """Parse a region unit_ref of any relation, or return None."""
    if "^" not in unit_ref:
        return None
    match = re.match(REGION_UNIT.format(COLLECTION_NAME_RE), unit_ref)
    if match is None:
        return None
    return RegionUnit(
        parent_ref=f"{match[1]}.{match[5]}",
        tag=match[2],
        page=int(match[3]) if match[3] is not None else None,
        box_hash=match[4],
    )


def parse_file_unit(name: str, unit_ref: str) -> FileUnit | None:
    """Parse a file, page, clip, or plugin sub-unit ref for collection `name`, or return None."""
    escaped = re.escape(name)
    match = re.match(FILE_UNIT.format(escaped), unit_ref)
    if match is not None:
        return FileUnit(
            file_ref=f"{match[1]}.{match[5]}",
            page=int(match[2]) if match[2] is not None else None,
            clip=int(match[3]) if match[3] is not None else None,
            step_us=int(match[4]) if match[4] is not None else None,
        )
    pmatch = re.match(PLUGIN_UNIT.format(escaped), unit_ref)
    if pmatch is not None:
        return FileUnit(
            file_ref=f"{pmatch[1]}.{pmatch[4]}",
            page=None,
            clip=None,
            step_us=None,
            plugin_kind=pmatch[2],
            plugin_id=pmatch[3],
        )
    return None


def clip_window_count(duration: float | None, step_us: int | None) -> int:
    """Number of consecutive whole-microsecond clip windows for `duration` seconds at `step_us` microseconds."""
    if duration is None or step_us is None or step_us < 1 or step_us >= MAX_STEP_US:
        return 0
    dur_us = round(duration * 1_000_000)
    if dur_us < 1:
        return 0
    return 1 + (dur_us - 1) // step_us
