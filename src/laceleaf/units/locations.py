"""Built-in citation location types, validation helpers, and normalized quote matching."""
from __future__ import annotations

import functools
import math
import numbers
import re
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..errors import LaceleafError
from ..media.formats import IMAGE_SUFFIXES
from ..schema import ensure_utf8
from . import plugins


def _check_utf8(value: object, label: str) -> str:
    if type(value) is not str:
        raise LaceleafError("citation_mismatch", f"{label} must be text")
    try:
        return ensure_utf8(value)
    except UnicodeEncodeError:
        raise LaceleafError("citation_mismatch", f"{label} must be valid UTF-8 text") from None


def _parse_finite_float(value: object, message: str) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise LaceleafError("citation_mismatch", message)
    try:
        num = float(value)
    except OverflowError:
        raise LaceleafError("citation_mismatch", message) from None
    if not math.isfinite(num):
        raise LaceleafError("citation_mismatch", message)
    return 0.0 if num == 0.0 else num


def _check_positive_int(value: object, label: str) -> int:
    if type(value) is not int or value < 1:
        raise LaceleafError("citation_mismatch", f"{label} must be a positive whole number")
    return value


@dataclass(frozen=True, slots=True)
class TextSpan:
    """Character offsets into a row column or PDF page text.

    `spans`, when set, is two or more `(start, end)` pieces in text order with text between them; `start` and
    `end` are then the first piece's start and the last piece's end, and the quote is the pieces joined by a space.
    """

    start: int
    end: int
    field: str | None = None
    page: int | None = None
    spans: tuple[tuple[int, int], ...] | None = None

    def __post_init__(self) -> None:
        if type(self.start) is not int or type(self.end) is not int or self.start < 0 or self.end < self.start:
            raise LaceleafError("citation_mismatch", f"invalid text span [{self.start!r}, {self.end!r})")
        if self.field is not None:
            _check_utf8(self.field, "field")
        if self.page is not None:
            _check_positive_int(self.page, "page")
        if self.spans is not None:
            pieces = self.spans
            ok = (
                type(pieces) is tuple
                and len(pieces) >= 2
                and all(type(p) is tuple and len(p) == 2 and all(type(v) is int for v in p) for p in pieces)
                and all(s < e for s, e in pieces)
                and all(pieces[i][1] < pieces[i + 1][0] for i in range(len(pieces) - 1))
                and (pieces[0][0], pieces[-1][1]) == (self.start, self.end)
            )
            if not ok:
                raise LaceleafError("citation_mismatch", f"invalid text span pieces {pieces!r}")

    @property
    def ranges(self) -> tuple[tuple[int, int], ...]:
        """The `(start, end)` pieces this span covers: its `spans`, or the one range `(start, end)`."""
        return self.spans if self.spans is not None else ((self.start, self.end),)

    def quote_of(self, text: str) -> str:
        """The quote this span names in `text`: its pieces joined by a space."""
        return " ".join(text[s:e] for s, e in self.ranges)


@dataclass(frozen=True, slots=True)
class TimeRange:
    """Start and end seconds inside an audio or video file."""

    t0: float
    t1: float

    def __post_init__(self) -> None:
        if (
            type(self.t0) is not float
            or type(self.t1) is not float
            or not (math.isfinite(self.t0) and math.isfinite(self.t1) and 0.0 <= self.t0 < self.t1)
        ):
            raise LaceleafError("citation_mismatch", f"invalid time range [{self.t0!r}, {self.t1!r})")


@dataclass(frozen=True, slots=True)
class Box:
    """A normalized [0, 1] top-left rectangle. A search hit's boxes are hit["highlights"] (search(highlights=True)).

    Shown over a page image by <laceleaf-page-viewer>; see help(laceleaf.open).
    """

    x0: float
    y0: float
    x1: float
    y1: float
    page: int | None = None
    width: float | None = None
    height: float | None = None

    def __post_init__(self) -> None:
        for name in ("x0", "y0", "x1", "y1"):
            if type(getattr(self, name)) is int and getattr(self, name) in (0, 1):
                object.__setattr__(self, name, float(getattr(self, name)))
        coords = (self.x0, self.y0, self.x1, self.y1)
        if any(type(v) is not float or not math.isfinite(v) for v in coords) or not (
            0.0 <= self.x0 < self.x1 <= 1.0 and 0.0 <= self.y0 < self.y1 <= 1.0
        ):
            raise LaceleafError("citation_mismatch", f"box {coords!r} must satisfy 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1")
        if self.page is not None:
            _check_positive_int(self.page, "page")
        if (self.width is None) != (self.height is None):
            raise LaceleafError("citation_mismatch", "box width and height must both be set or both be None")
        if self.width is not None and (
            type(self.width) is not float
            or type(self.height) is not float
            or not (math.isfinite(self.width) and math.isfinite(self.height) and self.width > 0.0 and self.height > 0.0)
        ):
            raise LaceleafError("citation_mismatch", "box width and height must be positive finite numbers")

    @property
    def rect(self) -> tuple[float, float, float, float]:
        return (self.x0, self.y0, self.x1, self.y1)


@dataclass(frozen=True, slots=True)
class WholeFile:
    """A whole non-text file (such as an image) with no sub-span or box."""


@dataclass(frozen=True, slots=True)
class WholeUnit:
    """A whole table or layer row with no column sub-span."""


# Built-in locations (TextSpan, TimeRange, Box, WholeFile, WholeUnit) plus user-registered plugin location objects.
Location = Any


def _check_time_range_unit(loc: TimeRange, unit: Mapping[str, Any], is_files: bool) -> bool:
    duration = unit.get("duration")
    if not is_files or duration is None:
        return False
    dur = float(duration)
    return 0.0 <= loc.t0 < loc.t1 <= max(dur, round(dur * 1_000_000) / 1_000_000)


def _check_box_unit(loc: Box, unit: Mapping[str, Any], is_files: bool) -> bool:
    if not is_files:
        return False
    kind = unit.get("kind")
    if kind is not None and kind not in ("pdf", "image"):
        return False
    if loc.page is not None:
        page_count = unit.get("page_count")
        return page_count is not None and 1 <= loc.page <= int(page_count)
    if kind == "pdf" or unit.get("page_count") is not None:
        return False
    return kind == "image" or Path(str(unit.get("blob") or unit.get("file") or "")).suffix.lower() in IMAGE_SUFFIXES


def _text_span_record(span: TextSpan) -> dict[str, Any]:
    record: dict[str, Any] = {"start": span.start, "end": span.end, "field": span.field, "page": span.page}
    if span.spans is not None:
        record["spans"] = [list(piece) for piece in span.spans]
    return record


def _register_builtin_locations() -> None:
    plugins._register_spec(plugins.LocationSpec(
        builtin=True,
        cls=TextSpan,
        kind="text_span",
        version=1,
        to_record=_text_span_record,
        from_record=lambda d, _v: TextSpan(
            int(d["start"]),
            int(d["end"]),
            field=d.get("field"),
            page=d.get("page"),
            spans=None if d.get("spans") is None else tuple((int(s), int(e)) for s, e in d["spans"]),
        ),
    ))
    plugins._register_spec(plugins.LocationSpec(
        builtin=True,
        cls=TimeRange,
        kind="time_range",
        version=1,
        to_record=lambda t: {"t0": t.t0, "t1": t.t1},
        from_record=lambda d, _v: TimeRange(float(d["t0"]), float(d["t1"])),
        readable_against=_check_time_range_unit,
    ))
    plugins._register_spec(plugins.LocationSpec(
        builtin=True,
        cls=Box,
        kind="box",
        version=1,
        to_record=lambda b: {
            "x0": b.x0,
            "y0": b.y0,
            "x1": b.x1,
            "y1": b.y1,
            "page": b.page,
            "width": b.width,
            "height": b.height,
        },
        from_record=lambda d, _v: Box(
            float(d["x0"]),
            float(d["y0"]),
            float(d["x1"]),
            float(d["y1"]),
            page=d.get("page"),
            width=d.get("width"),
            height=d.get("height"),
        ),
        readable_against=_check_box_unit,
    ))
    plugins._register_spec(plugins.LocationSpec(
        builtin=True,
        cls=WholeFile,
        kind="whole_file",
        version=1,
        to_record=lambda _w: {},
        from_record=lambda _d, _v: WholeFile(),
        readable_against=lambda _w, _u, is_files: is_files,
    ))
    plugins._register_spec(plugins.LocationSpec(
        builtin=True,
        cls=WholeUnit,
        kind="whole_unit",
        version=1,
        to_record=lambda _w: {},
        from_record=lambda _d, _v: WholeUnit(),
        readable_against=lambda _w, _u, is_files: not is_files,
    ))


_register_builtin_locations()


_NORM_CHAR_MAP: dict[str, str] = {
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2010": "-",
    "\u2011": "-",
    "\u2013": "-",
    "\u2014": "-",
    "\u2212": "-",
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
}
_LINE_HYPHEN_CHARS: frozenset[str] = frozenset({"-", "\u2010", "\u2011", "\u00ad"})
_LINE_HYPHEN_RE = re.compile(r"[-\u2010\u2011\u00ad][ \t\u00a0]*(?:\r\n|\n|\r)[ \t\u00a0]*")
# Format characters that change only display: ZWNJ/ZWJ, bidi marks, embeddings, isolates, and the BOM.
_IGNORABLE_CHARS: frozenset[str] = frozenset(
    "\u061c\u200c\u200d\u200e\u200f\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069\ufeff"
)
# Arabic harakat and tatweel, Hebrew cantillation and niqqud: vowel and reading marks that leave the letters alone.
_DROPPED_MARKS: frozenset[str] = frozenset(
    [chr(c) for c in range(0x064B, 0x0653)]
    + ["\u0640"]
    + [chr(c) for c in range(0x0591, 0x05BE)]
    + ["\u05bf", "\u05c1", "\u05c2", "\u05c4", "\u05c5", "\u05c7"]
)
# Compatibility decompositions that only change glyph shape or width (fullwidth, halfwidth, Arabic positional forms).
_SHAPE_DECOMPOSITION_TAGS: frozenset[str] = frozenset(
    {"<wide>", "<narrow>", "<initial>", "<medial>", "<final>", "<isolated>"}
)
_CJK_RANGES: tuple[tuple[int, int], ...] = (
    (0x3001, 0x303F),  # CJK punctuation (not U+3000, which is whitespace)
    (0x3040, 0x30FF),  # Hiragana, Katakana
    (0x3400, 0x4DBF),
    (0x4E00, 0x9FFF),
    (0xF900, 0xFAFF),
    (0xFF01, 0xFF60),  # fullwidth forms
    (0xFF61, 0xFF9F),  # halfwidth CJK punctuation and Katakana
    (0x20000, 0x3FFFF),
)
_NORMALIZE_CACHE_MAX_CHARS = 32_768
_NORMALIZE_CACHE_MAXSIZE = 16


def _is_cjk(ch: str) -> bool:
    cp = ord(ch)
    return any(lo <= cp <= hi for lo, hi in _CJK_RANGES)


def _is_cluster_continuation(ch: str) -> bool:
    """True for a char that belongs to the grapheme before it: a combining mark or a Hangul medial/final jamo."""
    return ch >= "\x80" and (unicodedata.category(ch)[0] == "M" or "\u1160" <= ch <= "\u11ff")


def _fold_char(ch: str) -> str:
    mapped = _NORM_CHAR_MAP.get(ch)
    if mapped is not None:
        return mapped
    if unicodedata.decomposition(ch).split(" ", 1)[0] in _SHAPE_DECOMPOSITION_TAGS:
        return unicodedata.normalize("NFKC", ch)
    return ch


def _is_cjk_line_break(text: str, run_start: int, run_end: int) -> bool:
    """True when the whitespace run `text[run_start:run_end]` holds a line break and sits between two CJK chars."""
    return (
        run_start > 0
        and run_end < len(text)
        and _is_cjk(text[run_start - 1])
        and _is_cjk(text[run_end])
        and any(c in "\n\r" for c in text[run_start:run_end])
    )


@functools.lru_cache(maxsize=4096)
def _fold_cluster(cluster: str, case_sensitive: bool) -> str:
    """Fold one grapheme cluster: shape forms, NFC, case (keeping `İ` as one `i`), then drop vowel marks."""
    if len(cluster) == 1 and cluster < "\x80":
        return cluster if case_sensitive else cluster.casefold()
    folded = unicodedata.normalize("NFC", "".join(_fold_char(c) for c in cluster))
    if not case_sensitive:
        folded = unicodedata.normalize("NFC", folded.replace("\u0130", "I").casefold())
    return "".join(c for c in folded if c not in _DROPPED_MARKS)


def _normalize_with_map_uncached(
    text: str,
    *,
    join_line_hyphens: bool = False,
    case_sensitive: bool = True,
) -> tuple[str, tuple[int, ...], tuple[int, ...]]:
    """Normalize whitespace, curly quotes, dashes, and PDF ligatures while mapping every char to raw offsets.

    Each grapheme cluster (a base char plus its combining marks or Hangul jamo) is also folded to NFC, with
    fullwidth/halfwidth and Arabic presentation forms mapped to their base letters, and Arabic harakat, tatweel and
    Hebrew niqqud dropped. ZWNJ/ZWJ and bidi control marks are dropped. Every output char of a cluster maps to the
    whole raw cluster, so a match never starts or ends inside one.

    Line-end hyphens (`-` followed by a line break) keep their literal `-` without an inserted space between word
    characters when `join_line_hyphens=False`, and are removed strictly between letter characters (`isalpha()`) when
    `join_line_hyphens=True`. With `join_line_hyphens=True`, a whitespace run containing a line break between two
    CJK characters is also removed.
    """
    out: list[str] = []
    starts: list[int] = []
    ends: list[int] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch.isspace():
            run_start = i
            i += 1
            while i < n and text[i].isspace():
                i += 1
            if join_line_hyphens and _is_cjk_line_break(text, run_start, i):
                continue
            out.append(" ")
            starts.append(run_start)
            ends.append(i)
            continue
        if ch in _LINE_HYPHEN_CHARS and i > 0:
            m = _LINE_HYPHEN_RE.match(text, i)
            if m is not None and m.end() < n:
                prev_ch, next_ch = text[i - 1], text[m.end()]
                if join_line_hyphens and prev_ch.isalpha() and next_ch.isalpha():
                    i = m.end()
                    continue
                if prev_ch.isalnum() and next_ch.isalnum():
                    out.append("-")
                    starts.append(i)
                    ends.append(i + 1)
                    i = m.end()
                    continue
        if ch in _IGNORABLE_CHARS:
            i += 1
            continue
        j = i + 1
        while j < n and _is_cluster_continuation(text[j]):
            j += 1
        for m_ch in _fold_cluster(text[i:j], case_sensitive):
            out.append(m_ch)
            starts.append(i)
            ends.append(j)
        i = j
    return "".join(out), tuple(starts), tuple(ends)


_normalize_with_map_cached = functools.lru_cache(maxsize=_NORMALIZE_CACHE_MAXSIZE)(
    _normalize_with_map_uncached
)


def _normalize_with_map(
    text: str,
    *,
    join_line_hyphens: bool = False,
    case_sensitive: bool = True,
) -> tuple[str, tuple[int, ...], tuple[int, ...]]:
    """Normalize text with raw offset maps, caching bounded-size inputs to avoid unbounded memory retention."""
    if len(text) > _NORMALIZE_CACHE_MAX_CHARS:
        return _normalize_with_map_uncached(
            text,
            join_line_hyphens=join_line_hyphens,
            case_sensitive=case_sensitive,
        )
    return _normalize_with_map_cached(
        text,
        join_line_hyphens=join_line_hyphens,
        case_sensitive=case_sensitive,
    )


_normalize_with_map.cache_info = _normalize_with_map_cached.cache_info  # type: ignore[attr-defined]
_normalize_with_map.cache_clear = _normalize_with_map_cached.cache_clear  # type: ignore[attr-defined]


def find_normalized_spans(
    text: str,
    quote: str,
    *,
    join_line_hyphens: bool = False,
    case_sensitive: bool = True,
) -> list[tuple[int, int]]:
    """Return all raw `(start, end)` spans in `text` whose normalized form matches normalized `quote`."""
    if not text or not quote or not quote.strip():
        return []
    norm_needle, _, _ = _normalize_with_map(
        quote,
        join_line_hyphens=join_line_hyphens,
        case_sensitive=case_sensitive,
    )
    if not norm_needle:
        return []
    norm_hay, raw_starts, raw_ends = _normalize_with_map(
        text,
        join_line_hyphens=join_line_hyphens,
        case_sensitive=case_sensitive,
    )
    return _mapped_spans(norm_hay, raw_starts, raw_ends, norm_needle)


def _mapped_spans(norm_hay: str, raw_starts: tuple[int, ...], raw_ends: tuple[int, ...],
                  norm_needle: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    needle_len = len(norm_needle)
    hay_len = len(norm_hay)
    pos = 0
    while (idx := norm_hay.find(norm_needle, pos)) >= 0:
        end_idx = idx + needle_len
        start_ok = idx == 0 or raw_starts[idx] >= raw_ends[idx - 1]
        end_ok = end_idx == hay_len or raw_ends[end_idx - 1] <= raw_starts[end_idx]
        if start_ok and end_ok:
            spans.append((raw_starts[idx], raw_ends[end_idx - 1]))
        pos = idx + 1
    return spans


def find_quote_spans(
    text: str,
    quote: str,
    *,
    case_sensitive: bool = True,
) -> list[tuple[int, int]]:
    """Locate raw `(start, end)` spans for `quote` in `text`: exact first, then hyphen-kept, then hyphen-joined."""
    if not text or not quote:
        return []
    if case_sensitive:
        exact: list[tuple[int, int]] = []
        pos = 0
        qlen = len(quote)
        while (idx := text.find(quote, pos)) >= 0:
            exact.append((idx, idx + qlen))
            pos = idx + 1
        if exact:
            return exact
    else:
        ci_exact = [m.span(1) for m in re.finditer(rf"(?=({re.escape(quote)}))", text, flags=re.IGNORECASE)]
        if ci_exact:
            return ci_exact
    if not quote.strip():
        return []
    for join_line in (False, True):
        spans = find_normalized_spans(
            text,
            quote,
            join_line_hyphens=join_line,
            case_sensitive=case_sensitive,
        )
        if spans:
            return spans
    return []
