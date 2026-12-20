"""Deterministic, geometry-preserving extraction from annotated document text.

This module does no OCR, model inference, I/O, or database access. A template
learns its anchors once from its immutable reference. Targets cannot invent new
keys.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ExtractionModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    def __laceleaf_fingerprint__(self) -> dict[str, Any]:
        return self.model_dump(mode="python")


class Box(ExtractionModel):
    x0: float = Field(ge=0, le=1, allow_inf_nan=False)
    y0: float = Field(ge=0, le=1, allow_inf_nan=False)
    x1: float = Field(ge=0, le=1, allow_inf_nan=False)
    y1: float = Field(ge=0, le=1, allow_inf_nan=False)

    @model_validator(mode="after")
    def ordered(self) -> Self:
        if self.x0 >= self.x1 or self.y0 >= self.y1:
            raise ValueError("A region must have positive width and height")
        return self


class PageRegion(ExtractionModel):
    page: int = Field(ge=1)
    box: Box


class PositionedToken(ExtractionModel):
    text: str
    box: Box
    granularity: Literal["word", "line", "block"] = "word"


class PositionedPage(ExtractionModel):
    page: int = Field(ge=1)
    width: float = Field(gt=0, allow_inf_nan=False)
    height: float = Field(gt=0, allow_inf_nan=False)
    tokens: list[PositionedToken]


class PositionedDocument(ExtractionModel):
    source_fingerprint: str = Field(min_length=1)
    pages: list[PositionedPage]

    @model_validator(mode="after")
    def page_order(self) -> Self:
        numbers = [page.page for page in self.pages]
        if numbers != sorted(set(numbers)):
            raise ValueError("Document pages must be unique and ordered")
        return self


class ExtractionField(ExtractionModel):
    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    kind: Literal["key_value", "value_only"] = "key_value"
    key: PageRegion | None = None
    value: PageRegion
    section_id: str | None = None

    @model_validator(mode="after")
    def field_kind(self) -> Self:
        if self.kind == "key_value" and self.key is None:
            raise ValueError("Key/value fields require a key region")
        if self.kind == "value_only" and self.key is not None:
            raise ValueError("Value-only fields cannot have a key region")
        if self.kind == "value_only" and self.section_id is not None:
            raise ValueError("Value-only fields cannot belong to repeated sections")
        return self


class PagePosition(ExtractionModel):
    page: int = Field(ge=1)
    y: float = Field(ge=0, le=1, allow_inf_nan=False)


class PageSpan(ExtractionModel):
    """A continuous full-width band, possibly spanning several pages."""

    start: PagePosition
    end: PagePosition

    @model_validator(mode="after")
    def ordered(self) -> Self:
        if (self.start.page, self.start.y) >= (self.end.page, self.end.y):
            raise ValueError("A section span must end after it starts")
        return self


class RepeatedSection(ExtractionModel):
    id: str = Field(min_length=1)
    name: str = "Repeated section"
    first: PageSpan
    rest: PageSpan

    @model_validator(mode="after")
    def full_width(self) -> Self:
        if (self.rest.start.page, self.rest.start.y) < (
            self.first.end.page,
            self.first.end.y,
        ):
            raise ValueError("Remaining instances must follow the first instance")
        return self


class IgnoreBand(ExtractionModel):
    box: Box


class ExtractionTemplate(ExtractionModel):
    reference_blob_id: str = ""
    reference_page: int | None = Field(default=None, ge=1)
    reference_fingerprint: str = Field(min_length=1)
    fields: list[ExtractionField] = Field(min_length=1, max_length=200)
    sections: list[RepeatedSection] = Field(default_factory=list, max_length=20)
    ignore_bands: list[IgnoreBand] = Field(default_factory=list, max_length=20)
    expand_values: bool = False
    look_every_page: bool = True
    continue_across_pages: bool = False

    @model_validator(mode="after")
    def identities(self) -> Self:
        for values, label in (
            ([f.id for f in self.fields], "field ids"),
            ([f.name for f in self.fields], "field names"),
            ([s.id for s in self.sections], "section ids"),
        ):
            if len(values) != len(set(values)):
                raise ValueError(f"Duplicate {label}")
        section_ids = {section.id for section in self.sections}
        if any(
            field.section_id is not None and field.section_id not in section_ids
            for field in self.fields
        ):
            raise ValueError("Field references an unknown repeated section")
        return self


class ExtractedCell(ExtractionModel):
    text: str | None
    status: Literal["extracted", "empty", "not_found"]
    regions: list[PageRegion] = Field(default_factory=list)
    diagnostic: str | None = None


class ExtractedRecord(ExtractionModel):
    cells: dict[str, ExtractedCell]


class DocumentExtraction(ExtractionModel):
    records: list[ExtractedRecord]
    diagnostics: list[str] = Field(default_factory=list)
    outcome: Literal["extracted", "zero_records", "error"]
    error_code: str | None = None


@dataclass(frozen=True)
class Anchor:
    id: str
    text: str
    region: PageRegion
    section_id: str | None
    requires_colon: bool = False
    label: str = ""


@dataclass(frozen=True)
class CompiledField:
    field: ExtractionField
    anchor: Anchor | None
    bottom: Anchor | None
    right: Anchor | None


@dataclass(frozen=True)
class AnchorContext:
    anchor: Anchor
    before: Anchor | None
    after: Anchor | None
    occurrence: int
    count: int
    total_count: int


@dataclass(frozen=True)
class CompiledTemplate:
    template: ExtractionTemplate
    fields: tuple[CompiledField, ...]
    anchors: tuple[Anchor, ...]
    section_limits: tuple[tuple[str, Anchor | None, Anchor | None, Anchor | None], ...]
    document_context: tuple[AnchorContext, ...]


@dataclass(frozen=True)
class _Hit:
    region: PageRegion

    @property
    def start(self) -> float:
        return self.region.page - 1 + self.region.box.y0

    @property
    def end(self) -> float:
        return self.region.page - 1 + self.region.box.y1


def positioned_tokens_text(tokens: Iterable[PositionedToken]) -> str:
    """Assemble positioned tokens into text while retaining inferred lines."""

    parts: list[str] = []
    previous: PositionedToken | None = None
    for token in tokens:
        if not token.text.strip():
            continue
        if previous is not None:
            same_line = (
                abs(token.box.y0 - previous.box.y0)
                < max(
                    token.box.y1 - token.box.y0,
                    previous.box.y1 - previous.box.y0,
                )
                * 0.6
            )
            parts.append(" " if same_line else "\n")
        parts.append(token.text)
        previous = token
    return "".join(parts).strip()


_LABEL_COLONS: tuple[str, ...] = (":", "\uff1a", "\ufe55")
_LABEL_SEPARATORS: frozenset[str] = frozenset(
    {
        " ",
        "\u00a0",
        "\u3000",
        "-",
        "/",
        "\u2010",
        "\uff0d",
        "\uff0f",
        "\u00b7",
        "\u30fb",
        "\u200c",
        "\u200d",
    }
)


def _is_word_start_char(ch: str) -> bool:
    cat = unicodedata.category(ch)
    return cat[0] == "L" or cat in ("Nd", "Nl", "Pc")


def _is_word_body_char(ch: str) -> bool:
    cat = unicodedata.category(ch)
    return cat[0] in ("L", "M") or cat in ("Nd", "Nl", "Pc") or ch in _LABEL_SEPARATORS


def _is_label_word(text: str) -> bool:
    """Return True for a plausible label word or phrase (Unicode letters, digits, combining marks; <= 80 chars)."""
    s = unicodedata.normalize("NFC", text.strip())
    if not s or len(s) > 80 or not _is_word_start_char(s[0]):
        return False
    return all(_is_word_body_char(ch) for ch in s[1:])


def _ends_with_colon(text: str) -> bool:
    return text.rstrip().endswith(_LABEL_COLONS)


def _is_colon_label_token(text: str) -> bool:
    """Return True for a colon-terminated label token like `STOP:`, `दिनांक:`, or `氏名：`."""
    s = text.strip()
    if not s or not s.endswith(_LABEL_COLONS):
        return False
    return _is_label_word(s[:-1].rstrip())


def _has_rtl_chars(text: str) -> bool:
    return any(unicodedata.bidirectional(ch) in ("R", "AL") for ch in text)


def _is_adjacent_colon(previous: PositionedToken, token: PositionedToken) -> bool:
    if token.text.strip() not in _LABEL_COLONS:
        return False
    height = max(previous.box.y1 - previous.box.y0, token.box.y1 - token.box.y0)
    if abs(token.box.y0 - previous.box.y0) > height * 0.5:
        return False
    gap = max(height * 1.5, 0.015)
    if token.box.x0 >= previous.box.x0 and token.box.x0 - previous.box.x1 <= gap:
        return True
    return _has_rtl_chars(previous.text) and token.box.x1 <= previous.box.x1 and previous.box.x0 - token.box.x1 <= gap


def _normalized_core(text: str) -> str:
    """Fold `text` to NFC lowercase without whitespace or punctuation (empty for punctuation-only text)."""
    folded = unicodedata.normalize("NFC", text).casefold()
    kept = "".join(ch for ch in folded if not ch.isspace() and unicodedata.category(ch)[0] != "P")
    return unicodedata.normalize("NFC", kept)


def _normalized(text: str) -> str:
    """Key text compared without case, spaces or punctuation (in NFC form), so OCR's `ReportingOfficer:`
    matches `Reporting Officer`. Symbols such as `$` and `€` and combining marks still count. A key made
    only of punctuation keeps it."""
    kept = _normalized_core(text)
    if kept:
        return kept
    folded = unicodedata.normalize("NFC", text).casefold()
    return unicodedata.normalize("NFC", "".join(folded.split()))


def _center_inside(inner: Box, outer: Box) -> bool:
    return (
        outer.x0 <= (inner.x0 + inner.x1) / 2 < outer.x1
        and outer.y0 <= (inner.y0 + inner.y1) / 2 < outer.y1
    )


def _overlap(a: Box, b: Box) -> bool:
    return a.x0 < b.x1 and b.x0 < a.x1 and a.y0 < b.y1 and b.y0 < a.y1


def _contains(outer: Box, inner: Box) -> bool:
    epsilon = 0.002
    return (
        outer.x0 - epsilon <= inner.x0
        and outer.y0 - epsilon <= inner.y0
        and outer.x1 + epsilon >= inner.x1
        and outer.y1 + epsilon >= inner.y1
    )


def _union(tokens: list[PositionedToken]) -> Box:
    return Box(
        x0=min(t.box.x0 for t in tokens),
        y0=min(t.box.y0 for t in tokens),
        x1=max(t.box.x1 for t in tokens),
        y1=max(t.box.y1 for t in tokens),
    )


def _tokens(
    document: PositionedDocument, page: int, template: ExtractionTemplate
) -> list[PositionedToken]:
    source = next((item for item in document.pages if item.page == page), None)
    if source is None:
        return []
    return [
        token
        for token in source.tokens
        if token.text.strip()
        and not any(
            _center_inside(token.box, band.box) for band in template.ignore_bands
        )
    ]


def _region_tokens(
    document: PositionedDocument, region: PageRegion, template: ExtractionTemplate
) -> tuple[list[PositionedToken], bool]:
    tokens = _tokens(document, region.page, template)
    coarse = any(
        token.granularity != "word"
        and _overlap(token.box, region.box)
        and not _contains(region.box, token.box)
        for token in tokens
    )
    return [token for token in tokens if _center_inside(token.box, region.box)], coarse


def _inside_span(region: PageRegion, span: PageSpan) -> bool:
    return (span.start.page, span.start.y) <= (region.page, region.box.y0) and (
        region.page,
        region.box.y1,
    ) <= (span.end.page, span.end.y)


def _annotated(region: PageRegion, template: ExtractionTemplate) -> bool:
    return any(
        marked.page == region.page and _overlap(marked.box, region.box)
        for field in template.fields
        for marked in (field.key, field.value)
        if marked is not None
    )


def _label_phrase(
    tokens: list[PositionedToken], index: int, page: int, template: ExtractionTemplate
) -> list[PositionedToken]:
    """Include adjacent words before a colon (left-to-right for LTR, right-to-left for RTL), never selected key/value text."""
    chosen = [tokens[index]]
    rtl: bool | None = None
    for previous in reversed(tokens[:index]):
        first = chosen[0]
        height = max(first.box.y1 - first.box.y0, previous.box.y1 - previous.box.y0)
        gap = max(height * 1.5, 0.015)
        if (
            abs(previous.box.y0 - first.box.y0) > height * 0.5
            or not _is_label_word(previous.text)
            or _annotated(PageRegion(page=page, box=previous.box), template)
        ):
            break
        ltr_adj = previous.box.x0 < first.box.x0 and first.box.x0 - previous.box.x1 <= gap
        rtl_adj = (
            (rtl is True or _has_rtl_chars(previous.text))
            and first.box.x1 <= previous.box.x1
            and previous.box.x0 - first.box.x1 <= gap
            and (rtl is None or previous.box.x0 > first.box.x0)
        )
        if rtl is None:
            if ltr_adj:
                rtl = False
            elif rtl_adj:
                rtl = True
            else:
                break
        elif (rtl and not rtl_adj) or (not rtl and not ltr_adj):
            break
        chosen.insert(0, previous)
    return chosen


def _compiled_anchor_sort_key(field: CompiledField) -> tuple[int, float, float]:
    anchor = field.anchor
    if anchor is None:
        raise ValueError(
            f"Repeated section field {field.field.name!r} requires a key anchor"
        )
    return (anchor.region.page, anchor.region.box.y0, anchor.region.box.x0)


def _validate_reference_sections(
    template: ExtractionTemplate, reference: PositionedDocument, pages: set[int]
) -> None:
    if reference.source_fingerprint != template.reference_fingerprint:
        raise ValueError(
            "Reference document fingerprint does not match the extraction template"
        )
    for section in template.sections:
        if any(
            position.page not in pages
            for span in (section.first, section.rest)
            for position in (span.start, span.end)
        ):
            raise ValueError("Repeated section references a missing page")
        if (
            not template.continue_across_pages
            and section.first.start.page != section.first.end.page
        ):
            raise ValueError(
                "A reference instance spanning pages needs continue_across_pages=True"
            )


def _trim_anchor_tokens(tokens: list[PositionedToken]) -> tuple[str, str, list[PositionedToken]]:
    """Return `(norm_text, label, core_tokens)` trimming edge punctuation-only tokens in O(K)."""
    joined_text = positioned_tokens_text(tokens)
    label = " ".join(joined_text.split())
    core_norm = _normalized_core(joined_text)
    if not core_norm:
        return _normalized(joined_text), label, tokens
    start = 0
    end = len(tokens)
    while start < end - 1 and not _normalized_core(tokens[start].text):
        start += 1
    while end > start + 1 and not _normalized_core(tokens[end - 1].text):
        end -= 1
    return core_norm, label, tokens[start:end]


def _compile_field_anchors(
    template: ExtractionTemplate, reference: PositionedDocument, pages: set[int]
) -> list[Anchor]:
    sections = {section.id: section for section in template.sections}
    field_anchors: list[Anchor] = []
    for field in template.fields:
        if field.value.page not in pages:
            raise ValueError(f"Field {field.name!r} references a missing page")
        if field.key is None:
            continue
        if field.key.page not in pages:
            raise ValueError(f"Field {field.name!r} references a missing page")
        if field.key.page != field.value.page:
            raise ValueError("Draw each example key and value on the same page")
        if field.section_id is not None:
            section = sections[field.section_id]
            if not _inside_span(field.key, section.first) or not _inside_span(
                field.value, section.first
            ):
                raise ValueError(
                    f"Field {field.name!r} must lie inside its first repeated instance"
                )
        tokens, coarse = _region_tokens(reference, field.key, template)
        if coarse:
            raise ValueError(
                f"The positioned text is too coarse to isolate key {field.name!r}"
            )
        if not tokens:
            raise ValueError(f"Key {field.name!r} contains no positioned text")
        norm_text, label, core = _trim_anchor_tokens(tokens)
        field_anchors.append(
            Anchor(
                field.id,
                norm_text,
                PageRegion(page=field.key.page, box=_union(core)),
                field.section_id,
                label=label,
            )
        )
    return field_anchors


def _compile_boundary_anchors(
    template: ExtractionTemplate, reference: PositionedDocument
) -> list[Anchor]:
    # Only explicit colon-terminated reference labels qualify as unselected
    # boundaries. Never train on selected values or arbitrary target prose.
    boundary_anchors: list[Anchor] = []
    for page in reference.pages:
        page_tokens = _tokens(reference, page.page, template)
        for index, token in enumerate(page_tokens):
            stripped = token.text.strip()
            standalone_colon = stripped in _LABEL_COLONS
            if not standalone_colon and not _is_colon_label_token(stripped):
                continue
            label = _label_phrase(page_tokens, index, page.page, template)
            if standalone_colon and len(label) < 2:
                continue
            region = PageRegion(page=page.page, box=_union(label))
            if any(_inside_span(region, section.rest) for section in template.sections):
                continue
            if _annotated(region, template):
                continue
            section_id = next(
                (
                    section.id
                    for section in template.sections
                    if _inside_span(region, section.first)
                ),
                None,
            )
            boundary_anchors.append(
                Anchor(
                    f"boundary:{page.page}:{index}",
                    _normalized(" ".join(item.text for item in label)),
                    region,
                    section_id,
                    requires_colon=True,
                )
            )
    return boundary_anchors


def _compile_fields(
    template: ExtractionTemplate,
    anchors: list[Anchor],
    field_anchors: list[Anchor],
) -> list[CompiledField]:
    anchors_by_field = {anchor.id: anchor for anchor in field_anchors}
    compiled: list[CompiledField] = []
    for field in template.fields:
        if field.kind == "value_only":
            compiled.append(
                CompiledField(field=field, anchor=None, bottom=None, right=None)
            )
            continue
        own = anchors_by_field[field.id]
        candidates = [
            anchor
            for anchor in anchors
            if anchor.id != own.id and anchor.section_id == field.section_id
        ]
        value = field.value
        bottom = [
            anchor
            for anchor in candidates
            if (anchor.region.page, anchor.region.box.y0) >= (value.page, value.box.y1)
            and abs(anchor.region.box.x0 - own.region.box.x0) < 0.08
            and not (
                field.section_id is None
                and any(
                    (value.page, value.box.y1)
                    <= (section.first.start.page, section.first.start.y)
                    <= (anchor.region.page, anchor.region.box.y0)
                    for section in template.sections
                )
            )
        ]
        right = [
            anchor
            for anchor in candidates
            if anchor.region.page == value.page
            and anchor.region.box.x0 >= value.box.x1
            and anchor.region.box.y0 < value.box.y1
            and anchor.region.box.y1 > value.box.y0
        ]
        compiled.append(
            CompiledField(
                field=field,
                anchor=own,
                bottom=min(
                    bottom,
                    key=lambda anchor: (anchor.region.page, anchor.region.box.y0),
                )
                if bottom
                else None,
                right=min(right, key=lambda anchor: anchor.region.box.x0)
                if right
                else None,
            )
        )
    return compiled


def _compile_section_limit(
    section: RepeatedSection,
    template: ExtractionTemplate,
    reference: PositionedDocument,
    compiled: list[CompiledField],
    anchors: list[Anchor],
) -> tuple[str, Anchor | None, Anchor | None, Anchor | None]:
    group_fields = sorted(
        (field for field in compiled if field.field.section_id == section.id),
        key=_compiled_anchor_sort_key,
    )
    if not group_fields:
        raise ValueError("Each repeated section needs at least one annotated field")
    first = group_fields[0].anchor
    assert first is not None
    reference_hits = _find_hits(first, reference, template)
    if not any(_inside_span(hit.region, section.rest) for hit in reference_hits):
        raise ValueError(
            f"Remaining instances for {section.name!r} contain no matching starting key"
        )
    # A surrounding unique label identifies the group when two groups use
    # the same field names. Missing target guards are an alignment failure,
    # not permission to consume records from the neighboring group.
    unique = [
        anchor
        for anchor in anchors
        if anchor.section_id is None
        and len(_find_hits(anchor, reference, template)) == 1
    ]
    before = [
        anchor
        for anchor in unique
        if (anchor.region.page, anchor.region.box.y1)
        <= (section.first.start.page, section.first.start.y)
    ]
    after = [
        anchor
        for anchor in unique
        if (anchor.region.page, anchor.region.box.y0)
        >= (section.rest.end.page, section.rest.end.y)
    ]
    outside = [
        hit
        for hit in reference_hits
        if not _inside_span(hit.region, section.first)
        and not _inside_span(hit.region, section.rest)
    ]
    needs_lower = any(
        (hit.region.page, hit.region.box.y0)
        < (section.first.start.page, section.first.start.y)
        for hit in outside
    )
    needs_upper = any(
        (hit.region.page, hit.region.box.y0)
        >= (section.rest.end.page, section.rest.end.y)
        for hit in outside
    )
    lower = (
        max(before, key=lambda anchor: (anchor.region.page, anchor.region.box.y1))
        if before and needs_lower
        else None
    )
    closing = (
        min(after, key=lambda anchor: (anchor.region.page, anchor.region.box.y0))
        if after
        else None
    )
    upper = closing if needs_upper else None
    if any(
        (
            lower is None
            or (hit.region.page, hit.region.box.y0)
            >= (lower.region.page, lower.region.box.y1)
        )
        and (
            upper is None
            or (hit.region.page, hit.region.box.y0)
            < (upper.region.page, upper.region.box.y0)
        )
        for hit in outside
    ):
        raise ValueError(
            "Repeated starting key also occurs outside its annotated section without distinguishing labels"
        )
    return (section.id, lower, upper, closing)


def _compile_document_context(
    template: ExtractionTemplate,
    reference: PositionedDocument,
    anchors: list[Anchor],
) -> list[AnchorContext]:
    document_anchors = [anchor for anchor in anchors if anchor.section_id is None]
    reference_hits = {
        anchor.id: _find_hits(anchor, reference, template)
        for anchor in document_anchors
    }
    context: list[AnchorContext] = []
    for anchor in document_anchors:
        neighbors = [
            other
            for other in document_anchors
            if other.id != anchor.id
            and len(reference_hits[other.id]) == 1
            and abs(other.region.box.x0 - anchor.region.box.x0) < 0.08
        ]
        previous = [
            other
            for other in neighbors
            if (other.region.page, other.region.box.y1)
            <= (anchor.region.page, anchor.region.box.y0)
        ]
        following = [
            other
            for other in neighbors
            if (other.region.page, other.region.box.y0)
            >= (anchor.region.page, anchor.region.box.y1)
        ]
        before = (
            max(previous, key=lambda item: (item.region.page, item.region.box.y1))
            if previous
            else None
        )
        after = (
            min(following, key=lambda item: (item.region.page, item.region.box.y0))
            if following
            else None
        )
        lower = _Hit(before.region).end if before else -1
        upper = _Hit(after.region).start if after else float("inf")
        candidates = [
            hit for hit in reference_hits[anchor.id] if lower <= hit.start < upper
        ]
        occurrence = next(
            (
                index
                for index, hit in enumerate(candidates)
                if hit.region == anchor.region
            ),
            None,
        )
        if occurrence is None:
            raise ValueError(
                f"Reference key {anchor.label or anchor.text!r} cannot be matched in its annotated context"
            )
        context.append(
            AnchorContext(
                anchor,
                before,
                after,
                occurrence,
                len(candidates),
                len(reference_hits[anchor.id]),
            )
        )
    return context


def compile_template(
    template: ExtractionTemplate, reference: PositionedDocument
) -> CompiledTemplate:
    """Freeze selected keys and neighboring label boundaries from the reference."""
    pages = {page.page for page in reference.pages}
    _validate_reference_sections(template, reference, pages)
    field_anchors = _compile_field_anchors(template, reference, pages)
    boundary_anchors = _compile_boundary_anchors(template, reference)
    anchors = [*field_anchors, *boundary_anchors]
    compiled = _compile_fields(template, anchors, field_anchors)
    section_limits = [
        _compile_section_limit(section, template, reference, compiled, anchors)
        for section in template.sections
    ]
    context = _compile_document_context(template, reference, anchors)
    return CompiledTemplate(
        template, tuple(compiled), tuple(anchors), tuple(section_limits), tuple(context)
    )


def _aligned_with_anchor_x(token: PositionedToken, anchor: Anchor) -> bool:
    if abs(token.box.x0 - anchor.region.box.x0) <= 0.08:
        return True
    return _has_rtl_chars(token.text) and abs(token.box.x1 - anchor.region.box.x1) <= 0.08


def _match_anchor_from(
    anchor: Anchor, page: int, tokens: list[PositionedToken], index: int
) -> _Hit | None:
    token = tokens[index]
    max_height = max((anchor.region.box.y1 - anchor.region.box.y0) * 2, 0.08)
    chosen: list[PositionedToken] = []
    for pos in range(index, len(tokens)):
        candidate = tokens[pos]
        if chosen and candidate.box.y0 - token.box.y0 > max_height:
            break
        text = _normalized(" ".join(item.text for item in [*chosen, candidate]))
        if not anchor.text.startswith(text):
            # Reading order can interleave an inline value before the
            # second line of its label. Skip only the separate right
            # lane, never arbitrary words inside the label's lane.
            if chosen and candidate.box.x0 > anchor.region.box.x1 + 0.04:
                continue
            break
        if (
            chosen
            and candidate.box.y0 > chosen[-1].box.y1 + 0.004
            and not _aligned_with_anchor_x(candidate, anchor)
        ):
            break
        chosen.append(candidate)
        if text == anchor.text:
            if not anchor.requires_colon or _ends_with_colon(candidate.text):
                return _Hit(PageRegion(page=page, box=_union(chosen)))
            if pos + 1 < len(tokens) and _is_adjacent_colon(candidate, tokens[pos + 1]):
                return _Hit(PageRegion(page=page, box=_union([*chosen, tokens[pos + 1]])))
            break
    return None


def _find_hits(
    anchor: Anchor, document: PositionedDocument, template: ExtractionTemplate
) -> list[_Hit]:
    hits: list[_Hit] = []
    for page in document.pages:
        if not template.look_every_page and page.page != anchor.region.page:
            continue
        tokens = _tokens(document, page.page, template)
        for index, token in enumerate(tokens):
            if not _aligned_with_anchor_x(token, anchor):
                continue
            matched = _match_anchor_from(anchor, page.page, tokens, index)
            if matched is not None:
                hits.append(matched)
    return sorted(hits, key=lambda hit: (hit.start, hit.region.box.x0))


def _missing(message: str) -> ExtractedCell:
    return ExtractedCell(text=None, status="not_found", diagnostic=message)


def _regions(
    document: PositionedDocument,
    template: ExtractionTemplate,
    left: float,
    right: float,
    start: float,
    end: float,
) -> list[PageRegion]:
    regions: list[PageRegion] = []
    if left < 0 or right > 1 or left >= right or start >= end:
        return regions
    for page in document.pages:
        low, high = max(0, start - (page.page - 1)), min(1, end - (page.page - 1))
        if low >= high:
            continue
        parts = [(low, high)]
        for band in template.ignore_bands:
            if band.box.x0 > left or band.box.x1 < right:
                continue
            parts = [
                interval
                for a, b in parts
                for interval in ((a, min(b, band.box.y0)), (max(a, band.box.y1), b))
                if interval[0] < interval[1]
            ]
        regions.extend(
            PageRegion(page=page.page, box=Box(x0=left, x1=right, y0=a, y1=b))
            for a, b in parts
        )
    return regions


def _read_regions(
    document: PositionedDocument,
    template: ExtractionTemplate,
    regions: list[PageRegion],
    *,
    expand_hint: bool,
) -> ExtractedCell:
    pieces: list[str] = []
    warnings: list[str] = []
    for region in regions:
        tokens, coarse = _region_tokens(document, region, template)
        if coarse:
            return _missing("Positioned text is too coarse to isolate the value region")
        # Words whose centre is inside the region are read whole, so only a word
        # the region overlaps but leaves out means the value may be cut short.
        cut = [
            token.text
            for token in _tokens(document, region.page, template)
            if token.granularity == "word"
            and _overlap(token.box, region.box)
            and not _center_inside(token.box, region.box)
        ]
        if cut:
            warning = f"Value region intersects a word it leaves out ({', '.join(map(repr, cut))}); resize the region"
            if expand_hint:
                warning += " or pass expand_values=True"
            warnings.append(warning)
        text = positioned_tokens_text(tokens)
        if text:
            pieces.append(text)
    text = "\n".join(pieces)
    return ExtractedCell(
        text=text,
        status="extracted" if text else "empty",
        regions=regions,
        diagnostic="; ".join(dict.fromkeys(warnings)) or None,
    )


def _position_cell(
    compiled: CompiledTemplate,
    field: CompiledField,
    document: PositionedDocument,
) -> ExtractedCell:
    value = field.field.value
    if not any(page.page == value.page for page in document.pages):
        return _missing(f"Fixed value page {value.page} is unavailable")
    ignored = any(
        band.box.x0 <= value.box.x0
        and band.box.x1 >= value.box.x1
        and band.box.y0 < value.box.y1
        and band.box.y1 > value.box.y0
        for band in compiled.template.ignore_bands
    )
    regions = (
        _regions(
            document,
            compiled.template,
            value.box.x0,
            value.box.x1,
            value.page - 1 + value.box.y0,
            value.page - 1 + value.box.y1,
        )
        if ignored
        else [value]
    )
    if not regions:
        return _missing("Fixed value region is unavailable after ignored areas")
    return _read_regions(document, compiled.template, regions, expand_hint=False)


def _apply_expansion_bounds(
    field: CompiledField,
    hit: _Hit,
    matched: dict[str, _Hit],
    right: float,
    end: float,
    bounds: tuple[float, float] | None,
    missing_final_boundary: str | None,
) -> tuple[float, float] | ExtractedCell:
    if field.bottom is None and missing_final_boundary is not None:
        return _missing(missing_final_boundary)
    for boundary, edge in ((field.bottom, "bottom"), (field.right, "right")):
        if boundary is None:
            continue
        boundary_hit = matched.get(boundary.id)
        if boundary_hit is None:
            return _missing(
                f"Expected {edge} boundary {boundary.text!r} was not found unambiguously"
            )
        if edge == "bottom":
            end = boundary_hit.start
        else:
            if boundary_hit.region.page != hit.region.page:
                return _missing("Right boundary moved to another page")
            right = boundary_hit.region.box.x0
    if bounds is not None and field.bottom is None:
        end = bounds[1]
    return (right, end)


def _clamp_cell_bounds(
    template: ExtractionTemplate,
    hit: _Hit,
    start: float,
    end: float,
    bounds: tuple[float, float] | None,
) -> tuple[float, float, list[str]] | ExtractedCell:
    warnings: list[str] = []
    if bounds is not None:
        if not template.expand_values and (
            start < bounds[0] - 0.002 or end > bounds[1] + 0.002
        ):
            return _missing(
                "Fixed value region extends outside its matched repeated record"
            )
        start, end = max(start, bounds[0]), min(end, bounds[1])
    if not template.continue_across_pages and (
        start < hit.region.page - 1 or end > hit.region.page
    ):
        if not template.expand_values or start < hit.region.page - 1:
            return _missing(
                "Value continues across a page; pass continue_across_pages=True"
            )
        end = hit.region.page
        warnings.append(
            "Expansion stops at the page boundary because continue_across_pages=False"
        )
    return (start, end, warnings)


def _key_missing(anchor: Anchor, found: list[_Hit], document: PositionedDocument) -> ExtractedCell:
    if not found:
        return _missing(f"Key {anchor.label or anchor.text!r} was not found")
    many_pages = len(document.pages) > 1
    places = ", ".join(
        (f"page {hit.region.page} " if many_pages else "") + f"y {hit.region.box.y0:.3f}"
        for hit in found
    )
    if len(found) == 1:
        return _missing(
            f"Key {anchor.label or anchor.text!r} was found once ({places}) but not in its place among the labels around it"
        )
    return _missing(f"Key {anchor.label or anchor.text!r} was found {len(found)} times ({places})")


def _cell(
    compiled: CompiledTemplate,
    field: CompiledField,
    document: PositionedDocument,
    matched: dict[str, _Hit],
    found: dict[str, list[_Hit]],
    bounds: tuple[float, float] | None = None,
    missing_final_boundary: str | None = None,
) -> ExtractedCell:
    if field.field.kind == "value_only":
        return _position_cell(compiled, field, document)
    assert field.anchor is not None
    hit = matched.get(field.anchor.id)
    if hit is None:
        return _key_missing(field.anchor, found.get(field.anchor.id, []), document)
    reference, value = field.anchor.region.box, field.field.value.box
    dx, dy = hit.region.box.x0 - reference.x0, hit.region.box.y0 - reference.y0
    left, right = value.x0 + dx, value.x1 + dx
    start = hit.region.page - 1 + value.y0 + dy
    end = hit.region.page - 1 + value.y1 + dy
    if compiled.template.expand_values:
        expanded = _apply_expansion_bounds(
            field, hit, matched, right, end, bounds, missing_final_boundary
        )
        if isinstance(expanded, ExtractedCell):
            return expanded
        right, end = expanded
    clamped = _clamp_cell_bounds(compiled.template, hit, start, end, bounds)
    if isinstance(clamped, ExtractedCell):
        return clamped
    start, end, warnings = clamped
    regions = _regions(document, compiled.template, left, right, start, end)
    if not regions:
        return _missing(
            "Matched value region is outside the page or has inconsistent boundaries"
        )
    extracted = _read_regions(document, compiled.template, regions, expand_hint=True)
    diagnostic = "; ".join(
        dict.fromkeys(
            [
                *warnings,
                *([extracted.diagnostic] if extracted.diagnostic else []),
            ]
        )
    )
    return extracted.model_copy(update={"diagnostic": diagnostic or None})


def _unique(
    hits: dict[str, list[_Hit]],
    start: float = -1,
    end: float = float("inf"),
    page: int | None = None,
) -> dict[str, _Hit]:
    result: dict[str, _Hit] = {}
    for identity, options in hits.items():
        candidates = [
            hit
            for hit in options
            if start <= hit.start < end and (page is None or hit.region.page == page)
        ]
        if len(candidates) == 1:
            result[identity] = candidates[0]
    return result


def _document_matches(
    compiled: CompiledTemplate, hits: dict[str, list[_Hit]]
) -> dict[str, _Hit]:
    result: dict[str, _Hit] = {}
    for context in compiled.document_context:
        before, after = context.before, context.after
        options = hits[context.anchor.id]
        # A unique label remains useful even when an unrelated neighboring
        # field is missing. Duplicate labels require their learned brackets.
        if context.total_count == 1 and len(options) == 1:
            result[context.anchor.id] = options[0]
            continue
        if any(
            anchor is not None and len(hits[anchor.id]) != 1
            for anchor in (before, after)
        ):
            continue
        lower = hits[before.id][0].end if before else -1
        upper = hits[after.id][0].start if after else float("inf")
        candidates = [hit for hit in options if lower <= hit.start < upper]
        if len(candidates) == context.count:
            result[context.anchor.id] = candidates[context.occurrence]
    # Verify neighborhood ordering rather than independently selecting each
    # label's ordinal. Reordered form blocks must not swap named outputs.
    invalid: set[str] = set()
    anchors = [
        item.anchor for item in compiled.document_context if item.anchor.id in result
    ]
    for index, left in enumerate(anchors):
        for right in anchors[index + 1 :]:
            if abs(left.region.box.x0 - right.region.box.x0) >= 0.08:
                continue
            source_order = _Hit(left.region).start - _Hit(right.region).start
            target_order = result[left.id].start - result[right.id].start
            if source_order * target_order < 0:
                invalid.update((left.id, right.id))
    return {
        identity: hit for identity, hit in result.items() if identity not in invalid
    }


@dataclass(frozen=True)
class _RepeatScope:
    template: ExtractionTemplate
    section: RepeatedSection
    fields: list[CompiledField]
    closing: Anchor | None
    closing_hits: list[_Hit]
    scope_end: float


def _repeat_record_bounds(
    scope: _RepeatScope,
    matches: dict[str, _Hit],
    start_hit: _Hit,
    next_hit: _Hit | None,
) -> tuple[float, float, str | None]:
    first = scope.fields[0]
    assert first.anchor is not None
    offset = (
        first.anchor.region.page
        - scope.section.first.start.page
        + first.anchor.region.box.y0
        - scope.section.first.start.y
    )
    lower = start_hit.start - offset
    missing_final_boundary: str | None = None
    if next_hit is not None and (
        scope.template.continue_across_pages
        or next_hit.region.page == start_hit.region.page
    ):
        upper = next_hit.start - offset
    else:
        last_matched = next(
            (
                field
                for field in reversed(scope.fields)
                if field.anchor is not None and field.anchor.id in matches
            ),
            first,
        )
        assert last_matched.anchor is not None
        last_hit = matches.get(last_matched.anchor.id, start_hit)
        tail = (
            scope.section.first.end.page
            - last_matched.anchor.region.page
            + scope.section.first.end.y
            - last_matched.anchor.region.box.y0
        )
        upper = last_hit.start + tail
        if (
            next_hit is None
            and scope.template.expand_values
            and scope.closing is not None
        ):
            if (
                len(scope.closing_hits) == 1
                and scope.closing_hits[0].start > start_hit.start
            ):
                upper = scope.closing_hits[0].start
            else:
                missing_final_boundary = (
                    f"Final repeated section boundary {scope.closing.text!r} "
                    "was not found unambiguously"
                )
    return (lower, min(upper, scope.scope_end), missing_final_boundary)


def _extract_repeat_group(
    compiled: CompiledTemplate,
    document: PositionedDocument,
    repeat_group_id: str,
    hits: dict[str, list[_Hit]],
    document_cells: dict[str, ExtractedCell],
) -> DocumentExtraction:
    template = compiled.template
    fields = sorted(
        (
            field
            for field in compiled.fields
            if field.field.section_id == repeat_group_id
        ),
        key=_compiled_anchor_sort_key,
    )
    if not fields:
        raise ValueError("Repeated section has no annotated fields")
    section = next(
        section for section in template.sections if section.id == repeat_group_id
    )
    first = fields[0]
    assert first.anchor is not None
    _, before, after, closing = next(
        item for item in compiled.section_limits if item[0] == repeat_group_id
    )
    if any(
        anchor is not None and len(hits[anchor.id]) != 1 for anchor in (before, after)
    ):
        return DocumentExtraction(
            records=[],
            outcome="zero_records",
            diagnostics=[
                "Repeated section's surrounding labels could not be matched unambiguously"
            ],
        )
    scope_start = hits[before.id][0].end if before is not None else -1
    scope_end = hits[after.id][0].start if after is not None else float("inf")
    if scope_start >= scope_end:
        return DocumentExtraction(
            records=[],
            outcome="zero_records",
            diagnostics=["Repeated section's surrounding labels are out of order"],
        )
    closing_hits = hits[closing.id] if closing is not None else []
    scoped_hits = {
        identity: [hit for hit in values if scope_start <= hit.start < scope_end]
        for identity, values in hits.items()
    }
    starts = scoped_hits[first.anchor.id]
    if not starts:
        partial = any(
            field.anchor is not None and scoped_hits[field.anchor.id]
            for field in fields[1:]
        )
        return DocumentExtraction(
            records=[],
            outcome="zero_records",
            diagnostics=["Repeated section start is missing, but later keys were found"]
            if partial
            else [],
        )
    group_anchors = {
        anchor.id for anchor in compiled.anchors if anchor.section_id == repeat_group_id
    }
    group_hits = {
        identity: values
        for identity, values in scoped_hits.items()
        if identity in group_anchors
    }
    repeat_scope = _RepeatScope(
        template=template,
        section=section,
        fields=fields,
        closing=closing,
        closing_hits=closing_hits,
        scope_end=scope_end,
    )
    records: list[ExtractedRecord] = []
    for index, start_hit in enumerate(starts):
        next_hit = starts[index + 1] if index + 1 < len(starts) else None
        end = next_hit.start if next_hit else float("inf")
        page = None if template.continue_across_pages else start_hit.region.page
        matches = _unique(group_hits, start_hit.start, end, page)
        in_record = {
            identity: [
                hit
                for hit in values
                if start_hit.start <= hit.start < end
                and (page is None or hit.region.page == page)
            ]
            for identity, values in group_hits.items()
        }
        # More than one instance of a non-start key between starts cannot be
        # assigned safely. Withhold this group instead of merging records.
        ambiguous = any(
            len(in_record[field.anchor.id]) > 1
            for field in fields[1:]
            if field.anchor is not None
        )
        if ambiguous:
            return DocumentExtraction(
                records=[],
                outcome="zero_records",
                diagnostics=[
                    "Repeated section boundaries are ambiguous; no rows were guessed"
                ],
            )
        lower, upper, missing_final_boundary = _repeat_record_bounds(
            repeat_scope, matches, start_hit, next_hit
        )
        cells = dict(document_cells)
        cells.update(
            {
                field.field.id: _cell(
                    compiled,
                    field,
                    document,
                    matches,
                    in_record,
                    (lower, upper),
                    missing_final_boundary,
                )
                for field in fields
            }
        )
        records.append(ExtractedRecord(cells=cells))
    return DocumentExtraction(records=records, outcome="extracted")


def extract_document(
    compiled: CompiledTemplate,
    document: PositionedDocument,
    repeat_group_id: str | None = None,
) -> DocumentExtraction:
    """Return one document's records without mutating inputs or inventing text."""
    template = compiled.template
    if repeat_group_id is not None and repeat_group_id not in {
        section.id for section in template.sections
    }:
        raise ValueError("Unknown repeated section")
    hits = {
        anchor.id: _find_hits(anchor, document, template) for anchor in compiled.anchors
    }
    document_fields = [
        field for field in compiled.fields if field.field.section_id is None
    ]
    document_matches = _document_matches(compiled, hits)
    document_cells = {
        field.field.id: _cell(compiled, field, document, document_matches, hits)
        for field in document_fields
    }
    if repeat_group_id is None:
        if not document_fields:
            raise ValueError("Choose a repeated section to extract its fields")
        cells = list(document_cells.values())
        if all(cell.status == "not_found" for cell in cells):
            return DocumentExtraction(
                records=[],
                outcome="zero_records",
                diagnostics=list(
                    dict.fromkeys(
                        f"{field.field.name}: {cell.diagnostic}"
                        for field, cell in zip(document_fields, cells, strict=True)
                        if cell.diagnostic
                    )
                )
                if any(
                    field.anchor is None or hits[field.anchor.id]
                    for field in document_fields
                )
                else [],
            )
        return DocumentExtraction(
            records=[ExtractedRecord(cells=document_cells)], outcome="extracted"
        )
    return _extract_repeat_group(
        compiled, document, repeat_group_id, hits, document_cells
    )
