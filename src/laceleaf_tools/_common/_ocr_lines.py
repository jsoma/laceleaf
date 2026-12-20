"""Shared OCR line parsing and normalized multi-line quote matching for `pdfs` and `extraction`."""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import laceleaf
from laceleaf.units import _normalize_with_map, span_line_indices
from laceleaf.units.locations import _mapped_spans

__all__ = [
    "PreparedOcrLines",
    "match_prepared_line_index_groups",
    "match_prepared_ocr_line_groups",
    "parse_ocr_box",
    "parse_ocr_lines",
    "prepare_ocr_lines",
]


def parse_ocr_box(item: Mapping[str, Any], page_num: int | None) -> laceleaf.Box | None:
    if all(k in item for k in ("x0", "y0", "x1", "y1")):
        raw_coords: Sequence[Any] = (item["x0"], item["y0"], item["x1"], item["y1"])
    elif isinstance(item.get("bbox"), (list, tuple)) and len(item["bbox"]) == 4:
        raw_coords = item["bbox"]
    else:
        return None
    coords: list[float] = []
    for val in raw_coords:
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            return None
        num = float(val)
        if not math.isfinite(num):
            return None
        coords.append(max(0.0, min(1.0, num)))
    x0, y0, x1, y1 = coords
    return laceleaf.Box(x0, y0, x1, y1, page=page_num) if (x0 < x1 and y0 < y1) else None


def parse_ocr_lines(
    lines: Sequence[Mapping[str, Any]],
    page_num: int | None,
) -> list[tuple[str, laceleaf.Box | None]]:
    """Keep every text line in the matching stream; lines missing valid geometry carry `box=None`."""
    parsed: list[tuple[str, laceleaf.Box | None]] = []
    for item in lines:
        line_text = item.get("text")
        if not isinstance(line_text, str):
            continue
        parsed.append((line_text, parse_ocr_box(item, page_num)))
    return parsed


class PreparedOcrLines:
    """Pre-parsed OCR lines, joined text, and cached normalized haystacks reused across lookups on one page."""

    __slots__ = ("parsed", "texts", "joined", "_norm_cache")

    parsed: tuple[tuple[str, laceleaf.Box | None], ...]
    texts: tuple[str, ...]
    joined: str
    _norm_cache: dict[tuple[bool, bool], tuple[str, list[int], list[int]]]

    def __init__(self, parsed: Sequence[tuple[str, laceleaf.Box | None]]) -> None:
        self.parsed = tuple(parsed)
        self.texts = tuple(text for text, _ in self.parsed)
        self.joined = "\n".join(self.texts)
        self._norm_cache = {}

    def find_spans(self, needle: str, *, join_line_hyphens: bool, case_sensitive: bool) -> list[tuple[int, int]]:
        if not self.joined or not needle or not needle.strip():
            return []
        norm_needle, _, _ = _normalize_with_map(
            needle,
            join_line_hyphens=join_line_hyphens,
            case_sensitive=case_sensitive,
        )
        if not norm_needle:
            return []
        key = (join_line_hyphens, case_sensitive)
        cached = self._norm_cache.get(key)
        if cached is None:
            cached = _normalize_with_map(
                self.joined,
                join_line_hyphens=join_line_hyphens,
                case_sensitive=case_sensitive,
            )
            self._norm_cache[key] = cached
        norm_hay, raw_starts, raw_ends = cached
        return _mapped_spans(norm_hay, raw_starts, raw_ends, norm_needle)


def prepare_ocr_lines(
    lines: Sequence[Mapping[str, Any]],
    page_num: int | None,
) -> PreparedOcrLines:
    return PreparedOcrLines(parse_ocr_lines(lines, page_num))


def match_prepared_line_index_groups(
    prepared: PreparedOcrLines,
    needle: str,
    *,
    match_case: bool,
) -> list[tuple[int, ...]]:
    if not prepared.parsed or not needle.strip():
        return []
    spans = prepared.find_spans(needle, join_line_hyphens=False, case_sensitive=match_case)
    if not spans:
        spans = prepared.find_spans(needle, join_line_hyphens=True, case_sensitive=match_case)
    if not spans:
        return []
    return span_line_indices(prepared.texts, spans)


def match_prepared_ocr_line_groups(
    prepared: PreparedOcrLines,
    needle: str,
    *,
    match_case: bool,
) -> list[tuple[laceleaf.Box, ...]]:
    """Return one tuple of exact measured line boxes per normalized match of `needle` over prepared OCR lines."""
    return [
        tuple(box for idx in group if (box := prepared.parsed[idx][1]) is not None)
        for group in match_prepared_line_index_groups(prepared, needle, match_case=match_case)
    ]
