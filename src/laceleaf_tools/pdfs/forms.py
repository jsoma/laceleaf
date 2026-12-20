"""Deterministic, geometry-preserving extraction for repeated PDF and OCR forms.

Builds an immutable, bucket-free `FormTemplate` from one annotated exemplar document, then
extracts matching records across a collection or page stream with exact per-field box citations.
"""
from __future__ import annotations

import math
import numbers
import re
import unicodedata
from collections.abc import Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass, field, replace
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import ValidationError

import laceleaf
from laceleaf import ConfiguredTool
from laceleaf.media.blobs import IMAGE_SUFFIXES, PDFIUM_LOCK, ensure, image_size, open_pdf, pdfium_text
from laceleaf.media.byte_facts import blob_fact, page_size
from laceleaf.pdfs.words import _group_raw_chars_to_words
from laceleaf.schema import LAYER_FIXED, NAME, digest
from laceleaf.storage.refs import parse_file_unit
from laceleaf.units import File, Page, Unit

from .._common._registry import copy_tool_metadata
from ._form_matcher import (
    Box as MatcherBox,
)
from ._form_matcher import (
    CompiledTemplate,
    DocumentExtraction,
    ExtractedRecord,
    ExtractionField,
    ExtractionTemplate,
    IgnoreBand,
    PagePosition,
    PageRegion,
    PageSpan,
    PositionedDocument,
    PositionedPage,
    PositionedToken,
    RepeatedSection,
    compile_template,
    extract_document,
)
from ._pdf import _extract_open_page_raw_chars

type BoxLike = laceleaf.Box | MatcherBox | tuple[float, float, float, float]
type SpanPoint = tuple[int, float]
type SpanLike = PageSpan | tuple[SpanPoint, SpanPoint]

_FORM_TOOL_VERSION: str = "1"
_ALLOWED_FIELD_TYPES: tuple[type[Any], ...] = (str, int, float, bool)
_RESERVED_FIELD_NAMES: frozenset[str] = frozenset({*(name.lower() for name in LAYER_FIXED), "file"})
_TRUE_BOOL_LITERALS: frozenset[str] = frozenset({"true", "yes", "y", "1", "x", "checked", "on"})
_FALSE_BOOL_LITERALS: frozenset[str] = frozenset({"false", "no", "n", "0", "unchecked", "off"})
_INT64_MIN: int = -0x8000000000000000
_INT64_MAX: int = 0x7FFFFFFFFFFFFFFF
_INT_GROUPED_RE = re.compile(r"^[+-]?(?:\d+|\d{1,3}(?:,\d{3})+)$")
_FLOAT_GROUPED_RE = re.compile(r"^[+-]?(?:(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|\d{1,3}(?:,\d{3})+(?:\.\d+)?)$")


def _invalid(msg: str) -> laceleaf.LaceleafError:
    return laceleaf.LaceleafError("invalid_argument", msg)


def _parse_real(value: object, *, clamp: bool = False) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (numbers.Real, Decimal)):
        return None
    try:
        num = float(value)
    except OverflowError:
        return None
    if not math.isfinite(num):
        return None
    if clamp:
        num = max(0.0, min(1.0, num))
    elif not 0.0 <= num <= 1.0:
        return None
    return 0.0 if num == 0.0 else num


def _parse_rect(raw: Sequence[Any], *, clamp: bool = False) -> tuple[float, float, float, float] | None:
    if len(raw) != 4:
        return None
    vals = [_parse_real(v, clamp=clamp) for v in raw]
    if any(v is None for v in vals):
        return None
    x0, y0, x1, y1 = (v for v in vals if v is not None)
    return (x0, y0, x1, y1) if (x0 < x1 and y0 < y1) else None


def _normalize_box(raw: object, label: str) -> laceleaf.Box:
    if isinstance(raw, (laceleaf.Box, MatcherBox)):
        coords: Sequence[Any] = (raw.x0, raw.y0, raw.x1, raw.y1)
    elif isinstance(raw, (tuple, list)):
        coords = raw
    else:
        raise _invalid(f"{label} must be a laceleaf.Box or 4-tuple (x0, y0, x1, y1), not {raw!r}")
    rect = _parse_rect(coords)
    if rect is None:
        raise _invalid(f"{label} {raw!r} must be 4 finite numbers with 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1")
    return laceleaf.Box(*rect)


def _normalize_page_point(raw: object, label: str) -> PagePosition:
    if isinstance(raw, PagePosition):
        return raw
    if not isinstance(raw, (tuple, list)) or len(raw) != 2:
        raise _invalid(f"{label} must be a (page, y) pair, not {raw!r}")
    page, y = raw
    if type(page) is not int or page < 1:
        raise _invalid(f"{label}.page must be an integer >= 1, not {page!r}")
    y_val = _parse_real(y)
    if y_val is None:
        raise _invalid(f"{label}.y must be a finite real number in [0, 1], not {y!r}")
    return PagePosition(page=page, y=y_val)


def _normalize_span(raw: object, label: str) -> PageSpan:
    if isinstance(raw, PageSpan):
        return raw
    if not isinstance(raw, (tuple, list)) or len(raw) != 2:
        raise _invalid(f"{label} must be a PageSpan or ((start_page, start_y), (end_page, end_y)), not {raw!r}")
    try:
        return PageSpan(start=_normalize_page_point(raw[0], f"{label}.start"), end=_normalize_page_point(raw[1], f"{label}.end"))
    except (ValueError, ValidationError) as exc:
        raise _invalid(f"invalid {label}: {exc}") from None


def _check_seq[T](raw: object, elem_type: type[T], name: str, *, non_empty: bool = False) -> list[T]:
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence) or (non_empty and not raw):
        raise _invalid(f"{name} must be a {'non-empty ' if non_empty else ''}sequence of {elem_type.__name__}")
    out: list[T] = []
    for item in raw:
        if not isinstance(item, elem_type):
            raise _invalid(f"each item in {name} must be a {elem_type.__name__}, not {type(item).__name__}")
        out.append(item)
    return out


@dataclass(frozen=True)
class FormField:
    """One field annotated on an exemplar form: either key-anchored (`key=`) or fixed-position (`key=None`)."""

    name: str
    value: laceleaf.Box
    key: laceleaf.Box | None = field(default=None, kw_only=True)
    page: int | None = field(default=None, kw_only=True)
    section: str | None = field(default=None, kw_only=True)
    type: Any = field(default=str, kw_only=True)

    if TYPE_CHECKING:
        def __init__(
            self, name: str, value: BoxLike, *, key: BoxLike | None = None,
            page: int | None = None, section: str | None = None, type: Any = str,
        ) -> None: ...

    def __post_init__(self) -> None:
        if (
            not isinstance(self.name, str)
            or not NAME.match(self.name)
            or self.name.lower().startswith("_laceleaf")
            or self.name.lower() in _RESERVED_FIELD_NAMES
        ):
            raise _invalid(f"form field name {self.name!r} must be a valid Laceleaf column identifier and not reserved")
        if self.page is not None and (type(self.page) is not int or self.page < 1):
            raise _invalid(f"form field {self.name!r} page must be an integer >= 1, not {self.page!r}")
        if not isinstance(self.type, type) or self.type not in _ALLOWED_FIELD_TYPES:
            raise _invalid(f"form field {self.name!r} type must be one of str, int, float, bool; got {self.type!r}")
        val_page = self.value.page if isinstance(self.value, laceleaf.Box) else None
        key_page = self.key.page if isinstance(self.key, laceleaf.Box) else None
        pages = {p for p in (self.page, val_page, key_page) if p is not None}
        if len(pages) > 1:
            raise _invalid(f"form field {self.name!r} has conflicting pages: page={self.page!r}, value.page={val_page!r}, key.page={key_page!r}")
        norm_value = _normalize_box(self.value, f"field {self.name!r} value")
        norm_key = None if self.key is None else _normalize_box(self.key, f"field {self.name!r} key")
        if self.section is not None:
            if not isinstance(self.section, str) or not self.section.strip():
                raise _invalid(f"form field {self.name!r} section must be a non-empty string or None, not {self.section!r}")
            if norm_key is None:
                raise _invalid(f"form field {self.name!r} belongs to repeated section {self.section!r} and must declare key=")
        object.__setattr__(self, "value", norm_value)
        object.__setattr__(self, "key", norm_key)
        object.__setattr__(self, "page", next(iter(pages)) if pages else None)

    def __laceleaf_fingerprint__(self) -> dict[str, Any]:
        return {
            "name": self.name, "value": self.value.rect, "key": None if self.key is None else self.key.rect,
            "page": self.page, "section": self.section, "type": self.type.__name__,
        }


@dataclass(frozen=True)
class FormSection:
    """A repeated section annotated on the exemplar by its first instance band and remaining instances band."""

    id: str
    first: PageSpan
    rest: PageSpan
    name: str = field(default="Repeated section", kw_only=True)

    if TYPE_CHECKING:
        def __init__(self, id: str, first: SpanLike, rest: SpanLike, *, name: str = "Repeated section") -> None: ...

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id.strip():
            raise _invalid(f"section id must be a non-empty string, not {self.id!r}")
        if not isinstance(self.name, str) or not self.name.strip():
            raise _invalid(f"section name must be a non-empty string, not {self.name!r}")
        norm_first = _normalize_span(self.first, f"section {self.id!r} first")
        norm_rest = _normalize_span(self.rest, f"section {self.id!r} rest")
        if (norm_rest.start.page, norm_rest.start.y) < (norm_first.end.page, norm_first.end.y):
            raise _invalid(f"section {self.id!r} rest span must follow its first span")
        object.__setattr__(self, "first", norm_first)
        object.__setattr__(self, "rest", norm_rest)

    def __laceleaf_fingerprint__(self) -> dict[str, Any]:
        return {"id": self.id, "name": self.name, "first": self.first.__laceleaf_fingerprint__(), "rest": self.rest.__laceleaf_fingerprint__()}


@dataclass(frozen=True)
class FormTemplate:
    """Immutable, self-contained compiled form template holding zero live bucket or file handles."""

    compiled: CompiledTemplate
    field_specs: tuple[FormField, ...]

    @property
    def template(self) -> ExtractionTemplate:
        return self.compiled.template

    @property
    def fields(self) -> tuple[FormField, ...]:
        return self.field_specs

    @property
    def sections(self) -> tuple[RepeatedSection, ...]:
        return tuple(self.compiled.template.sections)

    def __laceleaf_fingerprint__(self) -> dict[str, Any]:
        return {
            "template": self.compiled.template.__laceleaf_fingerprint__(),
            "field_types": [(spec.name, spec.type.__name__) for spec in self.field_specs],
            "anchors": [
                {"id": a.id, "text": a.text, "region": a.region.__laceleaf_fingerprint__(), "section_id": a.section_id, "requires_colon": a.requires_colon}
                for a in self.compiled.anchors
            ],
        }

    @classmethod
    def from_example(
        cls, example: File | Page | PositionedDocument, fields: Sequence[FormField], *,
        sections: Sequence[FormSection] = (), ignore_bands: Sequence[BoxLike] = (), source: Any = None,
        expand_values: bool = False, look_every_page: bool = True, continue_across_pages: bool = False,
    ) -> FormTemplate:
        return build_form_template(
            example, fields, sections=sections, ignore_bands=ignore_bands, source=source,
            expand_values=expand_values, look_every_page=look_every_page, continue_across_pages=continue_across_pages,
        )


def _is_image_file(unit: File) -> bool:
    return unit.page_count is None and (unit.kind == "image" or Path(unit.path).suffix.lower() in IMAGE_SUFFIXES)


def _extract_native_pdf_tokens(resolved: str, number: int) -> tuple[tuple[PositionedToken, ...], float, float]:
    """Extract and cache immutable word-level `PositionedToken`s for one native PDF page via the fast affine path."""
    def _compute() -> tuple[tuple[PositionedToken, ...], float, float]:
        with PDFIUM_LOCK:
            doc = open_pdf(resolved)
            if not 1 <= number <= len(doc):
                return (), 0.0, 0.0
            with closing(doc[number - 1]) as pdf_page, closing(pdf_page.get_textpage()) as textpage:
                raw_text, text = pdfium_text(textpage)
                raw_chars, page_w, page_h = _extract_open_page_raw_chars(pdf_page, textpage, raw_text, text)
        words = _group_raw_chars_to_words(text, raw_chars, page_w, page_h) if raw_chars else []
        blob_fact(resolved, number, "text", lambda: text)
        blob_fact(resolved, number, "size", lambda: (page_w, page_h))
        tokens = tuple(
            PositionedToken(
                text=w["text"],
                box=MatcherBox(x0=w["x0"], y0=w["y0"], x1=w["x1"], y1=w["y1"]),
                granularity="word",
            )
            for w in words
        )
        return tokens, page_w, page_h

    return blob_fact(resolved, number, "form_native_tokens", _compute)


def _pdf_page_tokens(page: Page, *, output_page: int | None = None) -> PositionedPage:
    """Extract normalized word-level `PositionedToken`s from a native PDF page via PDFium."""
    tokens, width, height = _extract_native_pdf_tokens(ensure(page.path), page.number)
    page_num = page.number if output_page is None else output_page
    return PositionedPage(page=page_num, width=width, height=height, tokens=list(tokens))


def _parse_input_ref_page(raw_ref: object) -> tuple[str | None, int | None]:
    """Return `(file_ref, page_or_None)` for a valid file or page `input_unit_ref`, else `(None, None)`."""
    if not isinstance(raw_ref, str) or not raw_ref:
        return None, None
    parsed = parse_file_unit(raw_ref.partition(":")[0], raw_ref)
    if parsed is None or parsed.clip is not None or parsed.plugin_kind is not None:
        return None, None
    return parsed.file_ref, parsed.page


def _matches_unit_input_ref(raw_ref: object, unit: File | Page) -> bool:
    """Match versioned `input_unit_ref` strictly to `unit` (preventing cross-collection or stale-revision leaks)."""
    if not isinstance(raw_ref, str) or not raw_ref:
        return False
    if isinstance(unit, Page):
        return raw_ref == unit.ref
    if raw_ref == unit.ref:
        return True
    file_ref, ref_page = _parse_input_ref_page(raw_ref)
    return file_ref == unit.ref and ref_page is not None


def _resolve_row_page(row: Mapping[str, Any], unit: File | Page) -> int:
    """Resolve a source row's page from `input_unit_ref` and/or `page`, rejecting contradictions."""
    raw_ref = row.get("input_unit_ref")
    _, ref_page = _parse_input_ref_page(raw_ref)
    raw_page = row.get("page")
    explicit_page: int | None = None
    if raw_page is not None:
        if isinstance(raw_page, bool) or not isinstance(raw_page, int) or raw_page < 1:
            raise _invalid(f"source page for {unit.file!r} must be a positive integer, not {raw_page!r}")
        explicit_page = raw_page
    if ref_page is not None and explicit_page is not None and ref_page != explicit_page:
        raise _invalid(f"contradictory source page {explicit_page} for input_unit_ref {raw_ref!r} (page {ref_page})")
    default_page = unit.number if isinstance(unit, Page) else 1
    resolved = ref_page if ref_page is not None else (explicit_page if explicit_page is not None else default_page)
    if isinstance(unit, Page) and resolved != unit.number:
        raise _invalid(f"contradictory source page {resolved} for page {unit.number} of {unit.file!r}")
    return resolved


def _rows_to_page_map(rows: Sequence[Mapping[str, Any]], unit: File | Page) -> dict[int, dict[str, Any]]:
    out: dict[int, dict[str, Any]] = {}
    for row in rows:
        page_num = _resolve_row_page(row, unit)
        if page_num in out:
            raise _invalid(f"ambiguous source rows: multiple rows match {unit.file!r} page {page_num}")
        out[page_num] = dict(row)
    return out


def _query_relation_pages(rel: Any, unit: File | Page) -> dict[int, dict[str, Any]]:
    cols = list(rel.columns)
    has_input_ref, has_file = "input_unit_ref" in cols, "file" in cols
    if not has_input_ref and not has_file:
        return {}
    if has_input_ref and isinstance(unit, Page):
        escaped_ref = unit.ref.replace("'", "''")
        query = f"input_unit_ref = '{escaped_ref}'"
    elif has_file:
        escaped = unit.file.replace("'", "''")
        query = f"file = '{escaped}' AND page = {unit.number}" if (isinstance(unit, Page) and "page" in cols) else f"file = '{escaped}'"
    else:
        escaped_ref = unit.ref.replace("'", "''")
        base, dot, ver = unit.ref.rpartition(".")
        if dot and base and ver:
            escaped_base = base.replace("'", "''")
            escaped_ver = ver.replace("'", "''")
            query = f"input_unit_ref = '{escaped_ref}' OR input_unit_ref LIKE '{escaped_base}p%.{escaped_ver}'"
        else:
            query = f"input_unit_ref = '{escaped_ref}'"
    rows = [dict(zip(cols, raw, strict=True)) for raw in rel.filter(query).fetchall()]
    if has_input_ref:
        rows = [row for row in rows if _matches_unit_input_ref(row.get("input_unit_ref"), unit)]
    return _rows_to_page_map(rows, unit)


def _using_layer_columns(unit: File | Page) -> dict[str, set[str]]:
    run = getattr(unit, "_run", None)
    if run is None or not hasattr(run, "using") or not unit.using:
        return {}
    names = list(run.using)
    schemas = getattr(run, "using_schemas", None)
    if schemas and len(schemas) == len(names):
        return {name: set(schema.names) for name, schema in zip(names, schemas, strict=True)}
    return {name: {k for row in unit.using[name] for k in row} for name in names}


def _require_positioned_cols(cols: Sequence[str] | set[str], desc: str, filename: str) -> None:
    if not ({"words", "lines"} & set(cols)):
        raise _invalid(f"{desc} for image file {filename!r} must include a 'words' or 'lines' column")


def _load_source_pages(unit: File | Page, source: Any, *, require_positioned: bool = False) -> dict[int, dict[str, Any]]:
    run = getattr(unit, "_run", None)
    has_using, has_ref = run is not None and hasattr(run, "using"), run is not None and hasattr(run, "reference_for")
    if source is not None:
        if isinstance(source, laceleaf.Relation):
            if require_positioned:
                _require_positioned_cols(source.columns, "source relation", unit.file)
            return _query_relation_pages(source, unit)
        if has_using and source in unit.using:
            if require_positioned:
                _require_positioned_cols(_using_layer_columns(unit).get(source, set()), f"using layer {source!r}", unit.file)
            return _rows_to_page_map(unit.using[source], unit)
        if has_ref and source in unit.reference:
            rel = unit.reference[source]
            if require_positioned:
                _require_positioned_cols(rel.columns, f"reference layer {source!r}", unit.file)
            return _query_relation_pages(rel, unit)
        if has_using or has_ref:
            raise _invalid(f"source {source!r} is not present in using= or reference= for this run")
        raise _invalid(f"source must be a laceleaf.Relation or None outside a run, not {type(source).__name__}")

    for layer_name, cols in _using_layer_columns(unit).items():
        if {"words", "lines"} & cols:
            return _rows_to_page_map(unit.using[layer_name], unit)
    if require_positioned:
        raise _invalid(f"image file {unit.file!r} requires a positioned-text source= or using= layer with 'words' or 'lines'")
    return {}


def _parse_source_items(raw_items: Sequence[Any], default_granularity: Literal["word", "line", "block"]) -> list[PositionedToken]:
    tokens: list[PositionedToken] = []
    for item in raw_items:
        if not isinstance(item, Mapping):
            continue
        raw_text = item.get("text")
        if not isinstance(raw_text, str) or not (text := raw_text.strip()):
            continue
        rect = _parse_rect((item.get("x0"), item.get("y0"), item.get("x1"), item.get("y1")), clamp=True)
        if rect is None:
            raise _invalid(
                f"invalid coordinates in positioned source item {item!r}: expected 4 finite numbers with x0 < x1 and y0 < y1"
            )
        raw_gran = item.get("granularity")
        gran: Literal["word", "line", "block"] = raw_gran if raw_gran in ("word", "line", "block") else default_granularity
        tokens.append(PositionedToken(text=text, box=MatcherBox(x0=rect[0], y0=rect[1], x1=rect[2], y1=rect[3]), granularity=gran))
    return tokens


def _tokens_from_source_row(row: Mapping[str, Any] | None) -> tuple[list[PositionedToken] | None, bool]:
    """Return `(tokens, fallback_to_pdf)` preferring `words`, then `lines`, falling back to PDF for embedded rows."""
    if row is None:
        return None, True
    raw_words = row.get("words")
    if isinstance(raw_words, (list, tuple)) and len(raw_words) > 0:
        return _parse_source_items(raw_words, "word"), False
    raw_lines = row.get("lines")
    if isinstance(raw_lines, (list, tuple)) and len(raw_lines) > 0:
        return _parse_source_items(raw_lines, "line"), False
    if row.get("method") == "embedded" or (raw_words is None and raw_lines is None):
        return None, True
    return [], False


def _boxes_overlap_native(a: MatcherBox, b: MatcherBox) -> bool:
    cx, cy = 0.5 * (b.x0 + b.x1), 0.5 * (b.y0 + b.y1)
    if a.x0 <= cx <= a.x1 and a.y0 <= cy <= a.y1:
        return True
    ix, iy = max(0.0, min(a.x1, b.x1) - max(a.x0, b.x0)), max(0.0, min(a.y1, b.y1) - max(a.y0, b.y0))
    min_w, min_h = min(a.x1 - a.x0, b.x1 - b.x0), min(a.y1 - a.y0, b.y1 - b.y0)
    return min_w > 0.0 and min_h > 0.0 and (ix / min_w) >= 0.35 and (iy / min_h) >= 0.35


def _is_duplicate_of_native(
    token: PositionedToken,
    native_entries: Sequence[tuple[MatcherBox, str]],
) -> bool:
    overlapping = [norm_text for box, norm_text in native_entries if _boxes_overlap_native(token.box, box)]
    if not overlapping:
        return False
    norm_tok = " ".join(unicodedata.normalize("NFC", token.text).casefold().split())
    if not norm_tok:
        return True
    norm_nat = " ".join(" ".join(overlapping).split())
    if norm_tok == norm_nat or norm_tok.replace(" ", "") == norm_nat.replace(" ", ""):
        return True
    tok_words = set(norm_tok.split())
    return bool(tok_words) and len(tok_words & set(norm_nat.split())) / len(tok_words) >= 0.5


def _row_explicit_rotation(row: Mapping[str, Any] | None) -> int | None:
    if row is None:
        return None
    raw = row.get("rotation")
    return raw if type(raw) is int and raw in (90, 180, 270) else None


def _page_doc_for_pdf(
    page: Page, row: Mapping[str, Any] | None, *, output_page: int,
) -> tuple[PositionedPage, bool, int | None]:
    """Build one `PositionedPage` for a PDF page and report `(page_doc, is_ocr, explicit_rotation)`."""
    method = row.get("method") if row is not None else None
    if isinstance(method, str) and method.startswith("embedded+ocr:"):
        native_page = _pdf_page_tokens(page, output_page=output_page)
        raw_words = row.get("words") if row is not None else None
        if isinstance(raw_words, (list, tuple)) and len(raw_words) > 0:
            extra = _parse_source_items(raw_words, "word")
        else:
            raw_lines = row.get("lines") if row is not None else None
            extra = _parse_source_items(raw_lines, "line") if isinstance(raw_lines, (list, tuple)) else []
        native_entries = [
            (nt.box, unicodedata.normalize("NFC", nt.text).casefold())
            for nt in native_page.tokens
        ]
        merged = [*native_page.tokens, *(tok for tok in extra if not _is_duplicate_of_native(tok, native_entries))]
        return PositionedPage(page=output_page, width=native_page.width, height=native_page.height, tokens=merged), False, None

    src_tokens, fallback = _tokens_from_source_row(row)
    if not fallback and src_tokens is not None:
        width, height = page_size(page.path, page.number)
        is_embedded = method == "embedded" or (method is None and row is not None and row.get("needs_ocr") is False)
        explicit_rot = None if is_embedded else _row_explicit_rotation(row)
        return PositionedPage(page=output_page, width=float(width), height=float(height), tokens=src_tokens), not is_embedded, explicit_rot
    return _pdf_page_tokens(page, output_page=output_page), False, None


def _document_fingerprint(pages: Sequence[PositionedPage]) -> str:
    payload = [
        (
            p.page, round(p.width, 3), round(p.height, 3),
            [(t.text, round(t.box.x0, 5), round(t.box.y0, 5), round(t.box.x1, 5), round(t.box.y1, 5), t.granularity) for t in p.tokens],
        )
        for p in pages
    ]
    return digest("form_doc", payload, size=16)


def _extract_positioned_document_with_rotations(
    target: File | Page | PositionedDocument,
    *,
    source: Any = None,
    page_override: int | None = None,
) -> tuple[PositionedDocument, set[int], dict[int, int]]:
    if isinstance(target, PositionedDocument):
        return target, set(), {}
    if isinstance(target, Page):
        source_pages = _load_source_pages(target, source)
        out_page = target.number if page_override is None else page_override
        page_doc, is_ocr, explicit_rot = _page_doc_for_pdf(target, source_pages.get(target.number), output_page=out_page)
        explicit = {out_page: explicit_rot} if explicit_rot is not None else {}
        return PositionedDocument(source_fingerprint=_document_fingerprint([page_doc]), pages=[page_doc]), ({out_page} if is_ocr else set()), explicit

    if isinstance(target, File):
        if target.page_count is not None:
            source_pages = _load_source_pages(target, source)
            built = [_page_doc_for_pdf(target.page(p), source_pages.get(p), output_page=p) for p in range(1, target.page_count + 1)]
            pages = [p for p, _, _ in built]
            ocr_pages = {p.page for p, is_ocr, _ in built if is_ocr}
            explicit = {p.page: rot for p, _, rot in built if rot is not None}
            return PositionedDocument(source_fingerprint=_document_fingerprint(pages), pages=pages), ocr_pages, explicit
        if _is_image_file(target):
            source_pages = _load_source_pages(target, source, require_positioned=True)
            row1 = source_pages.get(1)
            src_tokens, _ = _tokens_from_source_row(row1)
            img_w, img_h = image_size(ensure(target.path))
            if img_w is None or img_h is None or img_w <= 0 or img_h <= 0:
                raise _invalid(f"could not read image dimensions for {target.file!r}")
            page_doc = PositionedPage(page=1, width=float(img_w), height=float(img_h), tokens=src_tokens or [])
            explicit_rot = _row_explicit_rotation(row1)
            explicit = {1: explicit_rot} if explicit_rot is not None else {}
            return PositionedDocument(source_fingerprint=_document_fingerprint([page_doc]), pages=[page_doc]), {1}, explicit
        raise _invalid(f"extract_form only supports PDF files/pages and images with a positioned-text source, not {target.file!r}")

    raise _invalid(f"expected laceleaf.File, laceleaf.Page, or PositionedDocument, got {type(target).__name__}")


def _extract_positioned_document(
    target: File | Page | PositionedDocument,
    *,
    source: Any = None,
    page_override: int | None = None,
) -> tuple[PositionedDocument, set[int]]:
    doc, ocr_pages, _ = _extract_positioned_document_with_rotations(
        target, source=source, page_override=page_override,
    )
    return doc, ocr_pages


def _axis_step_balance(tokens: Sequence[PositionedToken], *, vertical: bool) -> int:
    """Net sign (`pos - neg`) of consecutive same-line token steps along y (vertical) or x (horizontal)."""
    balance = 0
    for a, b in zip(tokens, tokens[1:], strict=False):
        if vertical:
            cross_span = max(a.box.x1 - a.box.x0, b.box.x1 - b.box.x0)
            same_line = abs((b.box.x0 + b.box.x1) - (a.box.x0 + a.box.x1)) <= cross_span * 1.3
            delta = (b.box.y0 + b.box.y1) - (a.box.y0 + a.box.y1)
        else:
            cross_span = max(a.box.y1 - a.box.y0, b.box.y1 - b.box.y0)
            same_line = abs((b.box.y0 + b.box.y1) - (a.box.y0 + a.box.y1)) <= cross_span * 1.3
            delta = (b.box.x0 + b.box.x1) - (a.box.x0 + a.box.x1)
        if same_line and delta != 0.0:
            balance += 1 if delta > 0.0 else -1
    return balance


def _line_step_balance(tokens: Sequence[PositionedToken], *, vertical: bool = False) -> int:
    """Net sign (`pos - neg`) of consecutive cross-line token steps using strict interval separation."""
    balance = 0
    for a, b in zip(tokens, tokens[1:], strict=False):
        if vertical:
            if b.box.x0 >= a.box.x1:
                balance += 1
            elif a.box.x0 >= b.box.x1:
                balance -= 1
        elif b.box.y0 >= a.box.y1:
            balance += 1
        elif a.box.y0 >= b.box.y1:
            balance -= 1
    return balance


def _is_rtl_page(tokens: Sequence[PositionedToken]) -> bool:
    """Return True when strong RTL letters (`R`/`AL`) are at least as numerous as strong LTR letters (`L`)."""
    rtl = ltr = 0
    for tok in tokens:
        for ch in tok.text:
            bidi = unicodedata.bidirectional(ch)
            if bidi in ("R", "AL"):
                rtl += 1
            elif bidi == "L":
                ltr += 1
    return rtl > 0 and rtl >= ltr


def _detect_page_rotation(page: PositionedPage) -> int:
    """Infer CW page rotation (0, 90, 180, 270) for OCR tokens emitted in upright reading order.

    `ocr_pages(auto_rotate=True)` reads a rotated scan upright and maps word boxes back into the rotated
    page's coordinates so citations highlight the rotated page. This lets an upright exemplar match those
    sideways OCR boxes and then maps matched citation boxes back onto the rotated page ink.
    """
    horiz = vert = 0
    for tok in page.tokens:
        if len(tok.text.strip()) < 2:
            continue
        pw, ph = (tok.box.x1 - tok.box.x0) * page.width, (tok.box.y1 - tok.box.y0) * page.height
        horiz += int(pw > ph * 1.15)
        vert += int(ph > pw * 1.15)
    if vert > horiz:
        is_rtl = _is_rtl_page(page.tokens)
        line_bal = _line_step_balance(page.tokens, vertical=True)
        if line_bal != 0:
            return 270 if line_bal > 0 else 90
        bal = _axis_step_balance(page.tokens, vertical=True)
        if bal != 0:
            effective = -bal if is_rtl else bal
            return 90 if effective > 0 else 270
        dx_sum = sum((b.box.x0 + b.box.x1) - (a.box.x0 + a.box.x1) for a, b in zip(page.tokens, page.tokens[1:], strict=False))
        return 270 if dx_sum > 0 else 90
    if horiz > 0:
        line_bal = _line_step_balance(page.tokens)
        horiz_bal = _axis_step_balance(page.tokens, vertical=False)
        is_rtl = _is_rtl_page(page.tokens)
        if line_bal < 0 and (is_rtl or horiz_bal <= 0):
            return 180
        if line_bal == 0 and not is_rtl and horiz_bal < 0:
            return 180
    return 0


def _rotate_box(box: MatcherBox, rot_ccw: int) -> MatcherBox:
    if rot_ccw == 90:
        return MatcherBox(x0=box.y0, y0=1.0 - box.x1, x1=box.y1, y1=1.0 - box.x0)
    if rot_ccw == 180:
        return MatcherBox(x0=1.0 - box.x1, y0=1.0 - box.y1, x1=1.0 - box.x0, y1=1.0 - box.y0)
    if rot_ccw == 270:
        return MatcherBox(x0=1.0 - box.y1, y0=box.x0, x1=1.0 - box.y0, y1=box.x1)
    return box


def _normalize_ocr_orientations(
    doc: PositionedDocument,
    ocr_pages: set[int],
    explicit_rotations: Mapping[int, int] | None = None,
) -> tuple[PositionedDocument, dict[int, int]]:
    if not ocr_pages:
        return doc, {}
    rotations: dict[int, int] = {}
    new_pages: list[PositionedPage] = []
    for page in doc.pages:
        if page.page in ocr_pages:
            explicit = explicit_rotations.get(page.page) if explicit_rotations else None
            rot = explicit if explicit in (90, 180, 270) else _detect_page_rotation(page)
        else:
            rot = 0
        if not rot:
            new_pages.append(page)
            continue
        rotations[page.page] = rot
        w, h = (page.height, page.width) if rot in (90, 270) else (page.width, page.height)
        new_pages.append(
            PositionedPage(
                page=page.page, width=w, height=h,
                tokens=[PositionedToken(text=t.text, box=_rotate_box(t.box, rot), granularity=t.granularity) for t in page.tokens],
            )
        )
    return (PositionedDocument(source_fingerprint=doc.source_fingerprint, pages=new_pages), rotations) if rotations else (doc, {})


def _template_pages(template: ExtractionTemplate) -> set[int]:
    pages = {f.value.page for f in template.fields} | {f.key.page for f in template.fields if f.key is not None}
    for sec in template.sections:
        pages.update((sec.first.start.page, sec.first.end.page, sec.rest.start.page, sec.rest.end.page))
    return pages


def _remap_extraction(result: DocumentExtraction, *, remap_page: int | None, page_rotations: Mapping[int, int]) -> DocumentExtraction:
    if remap_page is None and not page_rotations:
        return result

    def _remap(reg: PageRegion) -> PageRegion:
        rot = page_rotations.get(reg.page, 0)
        box = _rotate_box(reg.box, (360 - rot) % 360) if rot else reg.box
        return PageRegion(page=remap_page if remap_page is not None else reg.page, box=box)

    return result.model_copy(
        update={
            "records": [
                ExtractedRecord(
                    cells={k: cell.model_copy(update={"regions": [_remap(r) for r in cell.regions]}) for k, cell in rec.cells.items()}
                )
                for rec in result.records
            ]
        }
    )


def _run_matcher(
    template: FormTemplate,
    target: File | Page | PositionedDocument,
    *,
    source: Any = None,
    repeat_group_id: str | None = None,
) -> DocumentExtraction:
    remap_page = target.number if (isinstance(target, Page) and target.number > 1 and _template_pages(template.template) == {1}) else None
    doc, ocr_pages, explicit_rotations = _extract_positioned_document_with_rotations(
        target, source=source, page_override=1 if remap_page is not None else None,
    )
    doc, page_rotations = _normalize_ocr_orientations(doc, ocr_pages, explicit_rotations)
    result = extract_document(template.compiled, doc, repeat_group_id=repeat_group_id)
    return _remap_extraction(result, remap_page=remap_page, page_rotations=page_rotations)


def _resolve_section_id(template: FormTemplate, section: str | None) -> str | None:
    sections = template.template.sections
    if not sections:
        if section is not None:
            raise _invalid(f"template has no repeated sections; cannot select section={section!r}")
        return None
    section_ids = [sec.id for sec in sections]
    if section is None:
        if len(section_ids) == 1:
            return section_ids[0]
        raise _invalid(f"template has multiple repeated sections ({section_ids!r}); pass section= to choose one")
    if not isinstance(section, str) or section not in section_ids:
        raise _invalid(f"unknown repeated section {section!r}; available: {section_ids!r}")
    return section


def _resolve_field_specs(fields: Sequence[FormField], default_page: int) -> list[FormField]:
    raw_fields = _check_seq(fields, FormField, "fields", non_empty=True)
    resolved: list[FormField] = []
    seen_lower: set[str] = set()
    for item in raw_fields:
        low = item.name.lower()
        if low in seen_lower:
            raise _invalid(f"duplicate form field name {item.name!r}")
        seen_lower.add(low)
        resolved.append(item if item.page is not None else replace(item, page=default_page))
    return resolved


def _rebase_page_example(
    example: Page, field_specs: list[FormField], section_specs: list[FormSection],
) -> tuple[list[FormField], list[FormSection]]:
    """Move a single-page example's boxes to page 1, so the template applies to any page it runs over."""
    def page_one(page: int, what: str) -> int:
        if page != example.number:
            raise _invalid(f"{what} is on page {page}, but the example is page {example.number} of {example.file!r}")
        return 1

    def span(raw: PageSpan, what: str) -> PageSpan:
        return PageSpan(
            start=PagePosition(page=page_one(raw.start.page, what), y=raw.start.y),
            end=PagePosition(page=page_one(raw.end.page, what), y=raw.end.y),
        )

    fields = [replace(spec, page=page_one(spec.page or example.number, f"form field {spec.name!r}")) for spec in field_specs]
    sections = [
        replace(sec, first=span(sec.first, f"section {sec.id!r}"), rest=span(sec.rest, f"section {sec.id!r}")) for sec in section_specs
    ]
    return fields, sections


def build_form_template(
    example: File | Page | PositionedDocument,
    fields: Sequence[FormField],
    *,
    sections: Sequence[FormSection] = (),
    ignore_bands: Sequence[BoxLike] = (),
    source: Any = None,
    expand_values: bool = False,
    look_every_page: bool = True,
    continue_across_pages: bool = False,
) -> FormTemplate:
    """Compile an immutable `FormTemplate` from one annotated exemplar document.

    A single `Page` example is treated as page 1, so the template applies to whatever page it runs over.
    """
    field_specs = _resolve_field_specs(fields, example.number if isinstance(example, Page) else 1)
    section_specs = _check_seq(sections, FormSection, "sections")
    if isinstance(example, Page):
        field_specs, section_specs = _rebase_page_example(example, field_specs, section_specs)
    if isinstance(ignore_bands, (str, bytes)) or not isinstance(ignore_bands, Sequence):
        raise _invalid("ignore_bands must be a sequence of boxes")
    norm_ignore = [
        IgnoreBand(box=MatcherBox(x0=b.x0, y0=b.y0, x1=b.x1, y1=b.y1))
        for i, raw_b in enumerate(ignore_bands)
        for b in (_normalize_box(raw_b, f"ignore_bands[{i}]"),)
    ]
    for flag_name, flag_val in (("expand_values", expand_values), ("look_every_page", look_every_page), ("continue_across_pages", continue_across_pages)):
        if type(flag_val) is not bool:
            raise _invalid(f"{flag_name} must be a bool, not {flag_val!r}")

    reference_doc, _ = _extract_positioned_document(example, source=source, page_override=1 if isinstance(example, Page) else None)
    matcher_fields = [
        ExtractionField(
            id=spec.name,
            name=spec.name,
            kind="key_value" if spec.key is not None else "value_only",
            key=PageRegion(page=spec.page or 1, box=MatcherBox(x0=spec.key.x0, y0=spec.key.y0, x1=spec.key.x1, y1=spec.key.y1)) if spec.key is not None else None,
            value=PageRegion(page=spec.page or 1, box=MatcherBox(x0=spec.value.x0, y0=spec.value.y0, x1=spec.value.x1, y1=spec.value.y1)),
            section_id=spec.section,
        )
        for spec in field_specs
    ]
    try:
        extraction_template = ExtractionTemplate(
            reference_blob_id=reference_doc.source_fingerprint[:16],
            reference_page=example.number if isinstance(example, Page) else None,
            reference_fingerprint=reference_doc.source_fingerprint,
            fields=matcher_fields,
            sections=[RepeatedSection(id=s.id, name=s.name, first=s.first, rest=s.rest) for s in section_specs],
            ignore_bands=norm_ignore,
            expand_values=expand_values,
            look_every_page=look_every_page,
            continue_across_pages=continue_across_pages,
        )
        compiled = compile_template(extraction_template, reference_doc)
    except (ValueError, ValidationError) as exc:
        raise _invalid(str(exc)) from None
    return FormTemplate(compiled=compiled, field_specs=tuple(field_specs))


def inspect_form(
    template: FormTemplate,
    target: File | Page | PositionedDocument,
    *,
    source: Any = None,
    section: str | None = None,
) -> DocumentExtraction:
    """Run a compiled `FormTemplate` directly on one target document and return raw per-cell regions and diagnostics."""
    if not isinstance(template, FormTemplate):
        raise _invalid(f"template must be a FormTemplate, not {type(template).__name__}")
    return _run_matcher(template, target, source=source, repeat_group_id=_resolve_section_id(template, section))


def _coerce_number(text: str, target_type: type[Any], name: str) -> tuple[Any, str | None]:
    raw = text.strip()
    pattern = _INT_GROUPED_RE if target_type is int else _FLOAT_GROUPED_RE
    if not pattern.match(raw):
        return None, f"could not parse {target_type.__name__} from {text!r}"
    cleaned = raw.replace(",", "")
    try:
        parsed: int | float = int(cleaned) if target_type is int else float(cleaned)
    except ValueError:
        return None, f"could not parse {target_type.__name__} from {text!r}"
    if target_type is int and not (_INT64_MIN <= parsed <= _INT64_MAX):
        return None, f"integer {parsed} exceeds 64-bit range for field {name!r}"
    if target_type is float and not math.isfinite(parsed):
        return None, f"could not parse finite float from {text!r}"
    return parsed, None


def _coerce_value(text: str, target_type: type[Any], name: str) -> tuple[Any, str | None]:
    if target_type is str:
        return text, None
    if target_type in (int, float):
        return _coerce_number(text, target_type, name)
    if target_type is bool:
        low = text.strip().casefold()
        if low in _TRUE_BOOL_LITERALS:
            return True, None
        if low in _FALSE_BOOL_LITERALS:
            return False, None
        return None, f"could not parse bool from {text!r}"
    return None, f"unsupported target type {target_type!r}"


def _cite_form_region(unit: File | Page, reg: PageRegion, *, quote: str, label: str, meta: Mapping[str, Any]) -> laceleaf.Citation:
    bbox = (reg.box.x0, reg.box.y0, reg.box.x1, reg.box.y1)
    if isinstance(unit, File) and unit.page_count is not None:
        return unit.cite(quote, page=reg.page, bbox=bbox, label=label, meta=meta)
    return unit.cite(quote, bbox=bbox, label=label, meta=meta)


def _validate_extract_options(
    template: Any, *, source: Any, section: str | None, include_diagnostics: Any, on_zero_records: Any,
) -> tuple[FormTemplate, str | None]:
    if not isinstance(template, FormTemplate):
        raise _invalid(f"template must be a FormTemplate, not {type(template).__name__}")
    if source is not None and not isinstance(source, (str, laceleaf.Relation, laceleaf.InputHandle)):
        raise _invalid(f"source must be None, a relation name, a laceleaf.Relation, or InputHandle, not {type(source).__name__}")
    if isinstance(source, str) and not source.strip():
        raise _invalid("source relation name must be non-empty")
    if type(include_diagnostics) is not bool:
        raise _invalid(f"include_diagnostics must be a bool, not {include_diagnostics!r}")
    if on_zero_records not in ("skip", "error"):
        raise _invalid(f"on_zero_records must be 'skip' or 'error', not {on_zero_records!r}")
    section_id = _resolve_section_id(template, section)
    if include_diagnostics and any(
        spec.name.lower() == "diagnostics" for spec in template.field_specs if spec.section is None or spec.section == section_id
    ):
        raise _invalid("include_diagnostics=True collides with a form field named 'diagnostics'")
    return template, section_id


def _form_columns(settings: Mapping[str, Any]) -> dict[str, Any]:
    template, section_id = _validate_extract_options(
        settings.get("template"),
        source=settings.get("source"),
        section=settings.get("section"),
        include_diagnostics=settings.get("include_diagnostics", False),
        on_zero_records=settings.get("on_zero_records", "skip"),
    )
    cols: dict[str, Any] = {spec.name: spec.type for spec in template.field_specs if spec.section is None or spec.section == section_id}
    if settings.get("include_diagnostics", False):
        cols["diagnostics"] = list[str]
    return cols


def _record_to_row(
    unit: File | Page,
    record: Any,
    *,
    active_fields: Sequence[FormField],
    base_diagnostics: Sequence[str],
    row_key: str | None,
    include_diagnostics: bool,
) -> dict[str, Any]:
    row: dict[str, Any] = {"key": row_key} if row_key is not None else {}
    cites: list[laceleaf.Citation] = []
    diagnostics: list[str] = list(base_diagnostics)

    for spec in active_fields:
        cell = record.cells.get(spec.name)
        if cell is None or cell.status == "not_found":
            row[spec.name] = None
            if cell is not None and cell.diagnostic:
                diagnostics.append(f"{spec.name}: {cell.diagnostic}")
            continue
        parse_err: str | None = None
        if cell.status == "empty":
            row[spec.name] = "" if spec.type is str else None
        else:
            row[spec.name], parse_err = _coerce_value(cell.text or "", spec.type, spec.name)
        cell_diag = "; ".join(d for d in (cell.diagnostic, parse_err) if d)
        if cell_diag:
            diagnostics.append(f"{spec.name}: {cell_diag}")
        quote = cell.text if (cell.status == "extracted" and len(cell.regions) == 1 and cell.text) else ""
        meta: dict[str, Any] = {"grounding": "form_box", "status": cell.status}
        if cell_diag:
            meta["diagnostic"] = cell_diag
        for reg in cell.regions:
            cites.append(_cite_form_region(unit, reg, quote=quote, label=spec.name, meta=meta))

    if include_diagnostics:
        row["diagnostics"] = list(dict.fromkeys(diagnostics))
    if cites:
        row["cite"] = cites
    return row


@laceleaf.tool(name="extract_form", columns=_form_columns, reference_args=("source",), version=_FORM_TOOL_VERSION, paid=False)
def _extract_form_tool(
    unit: Unit,
    *,
    template: FormTemplate,
    source: Any = None,
    section: str | None = None,
    include_diagnostics: bool = False,
    on_zero_records: Literal["skip", "error"] = "skip",
) -> list[dict[str, Any]]:
    if not isinstance(unit, (File, Page)):
        raise _invalid(f"extract_form runs over laceleaf.File or laceleaf.Page units, not {type(unit).__name__}")
    repeat_group_id = _resolve_section_id(template, section)
    result = _run_matcher(template, unit, source=source, repeat_group_id=repeat_group_id)
    if result.outcome == "error":
        raise laceleaf.LaceleafError(result.error_code or "form_extraction_error", "; ".join(result.diagnostics) or f"form extraction failed on {unit.file!r}")

    active_fields = [spec for spec in template.field_specs if spec.section is None or spec.section == repeat_group_id]
    emit_key = bool(template.template.sections) or len(result.records) > 1
    # A record that read no text and missed some field's key is not a match: only a generic key such as
    # "Date:" lined up. A record whose keys were all found keeps its row even when every value box is
    # blank, and coercion happens later, so a value that was read but fails to parse keeps its row too.
    active_names = {spec.name for spec in active_fields}

    def is_match(record: Any) -> bool:
        statuses = [cell.status for name, cell in record.cells.items() if name in active_names]
        return "extracted" in statuses or "not_found" not in statuses

    matched = [(idx, record) for idx, record in enumerate(result.records) if is_match(record)]
    if not matched:
        if on_zero_records == "error":
            diagnostics = list(result.diagnostics) or [
                f"{name}: {cell.diagnostic}" for record in result.records for name, cell in record.cells.items() if cell.diagnostic
            ]
            raise laceleaf.LaceleafError("form_not_matched", "; ".join(dict.fromkeys(diagnostics)) or f"form template did not match {unit.file!r}")
        return []
    return [
        _record_to_row(
            unit, record, active_fields=active_fields, base_diagnostics=result.diagnostics,
            row_key=str(idx) if emit_key else None, include_diagnostics=include_diagnostics,
        )
        for idx, record in matched
    ]


def extract_form(
    template: FormTemplate,
    *,
    source: Any = None,
    section: str | None = None,
    include_diagnostics: bool = False,
    on_zero_records: Literal["skip", "error"] = "skip",
) -> ConfiguredTool:
    """Configure deterministic repeated-form extraction over PDF files, PDF pages, or images with positioned OCR.

    No LLM: each field is read from its template box and cited to it (`grounding="form_box"`). Build the template
    with `build_form_template(b["forms"].row(ref), [FormField("total", box, key=label_box)])`; it takes a `File`
    or `Page` unit, not a row dict. A page where no field read text and a key was missing produces no row
    (`on_zero_records="error"` fails it with `form_not_matched`). `include_diagnostics=True` reports parse errors.
    """
    _validate_extract_options(
        template, source=source, section=section, include_diagnostics=include_diagnostics, on_zero_records=on_zero_records,
    )
    settings: dict[str, Any] = {
        "template": template,
        "source": source,
        "include_diagnostics": include_diagnostics,
        "on_zero_records": on_zero_records,
    }
    if section is not None:
        settings["section"] = section
    return ConfiguredTool(fn=_extract_form_tool.fn, settings=settings)


copy_tool_metadata(extract_form, _extract_form_tool, copy_signature=False)

__all__ = [
    "BoxLike",
    "FormField",
    "FormSection",
    "FormTemplate",
    "build_form_template",
    "extract_form",
    "inspect_form",
]
