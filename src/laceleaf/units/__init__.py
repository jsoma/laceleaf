"""Internal module. Do not import directly; use the public laceleaf.Bucket API instead (see help(laceleaf)).

What a tool is handed: a row, a page, a file or a clip, and the citations it can make from them.
"""
from __future__ import annotations

import dataclasses
import datetime
import functools
import html
import weakref
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, overload

import pyarrow as pa

from ..errors import LaceleafError
from ..media.blobs import IMAGE_SUFFIXES, ensure, image_size, open_oriented_image
from ..media.byte_facts import blob_fact, file_text, page_size, page_text
from ..pdfs.ops import OcrGateDecision, pdf_page_ocr_gate, render_pdf_page_image
from ..schema import Point as Point
from ..schema import row_parent
from ..storage.handles import _meta
from ..storage.refs import page_ref
from .citation_model import Citation as Citation
from .citation_model import _bbox_cite, _extra_ref_tag, _location_cite, _whole_file_cite
from .citation_model import _own_page as _own_page
from .citation_model import _seed_chain_cache as _seed_chain_cache
from .citation_model import _span_cite as _span_cite
from .citation_model import _surface_from_chain as _surface_from_chain
from .citation_model import _time_cite as _time_cite
from .citation_model import citation_ref as citation_ref
from .citation_model import locate as locate
from .citation_model import locate_pieces as locate_pieces
from .locations import Box as Box
from .locations import Location as Location
from .locations import TextSpan as TextSpan
from .locations import TimeRange as TimeRange
from .locations import WholeFile as WholeFile
from .locations import WholeUnit as WholeUnit
from .locations import _normalize_with_map as _normalize_with_map
from .locations import _parse_finite_float as _parse_finite_float
from .locations import find_normalized_spans as find_normalized_spans
from .locations import find_quote_spans as find_quote_spans
from .pdf_geometry import PageChar as PageChar
from .pdf_geometry import _range_boxes as _range_boxes
from .pdf_geometry import pdf_page_chars as pdf_page_chars
from .pdf_geometry import pdf_page_rects as pdf_page_rects
from .pdf_geometry import span_line_indices as span_line_indices
from .region_geometry import CHAR_CONTAINMENT_EPS as _REGION_CHAR_EPS
from .region_geometry import STRICT_CONTAINMENT_EPS as _REGION_STRICT_EPS
from .region_geometry import box_fully_inside as _box_contains_box
from .region_geometry import crop_pixel_bounds as _crop_pixel_bounds
from .region_geometry import remap_box_to_page as _remap_box


class Document:
    """A document a tool makes, as a column value. To read your PDFs, use laceleaf_tools.read_pages(b, "files").

    `made` says which call made it: "pages" (pages `first` to `last` of the file unit) or "new" (`data`, bytes or
    a path, under a file name).
    The calls check nothing; the value is checked when its unit finishes."""

    __slots__ = ("unit", "made", "first", "last", "data", "name", "cite")

    unit: Unit
    made: str
    first: int | None
    last: int | None
    data: object
    name: str | None
    cite: Citation | None

    def __init__(
        self,
        unit: Unit,
        made: str,
        first: int | None = None,
        last: int | None = None,
        data: object = None,
        name: str | None = None,
        cite: Citation | None = None,
    ) -> None:
        self.unit, self.made = unit, made
        self.first, self.last, self.data, self.name, self.cite = first, last, data, name, cite


class Result(dict[str, Any]):
    """A result that names the unit it belongs to. Made by `unit.result(...)`."""

    __slots__ = ("unit_ref", "failure_message")
    unit_ref: str
    failure_message: str


class _NameMap[V](Mapping[Any, V]):
    """Read-only mapping keyed by relation name that also accepts Relation or InputHandle handles."""

    __slots__ = ("_data",)
    _data: Mapping[str, V]

    def __init__(self, data: Mapping[str, V]) -> None:
        self._data = data

    @staticmethod
    def _key(key: object) -> str | None:
        if isinstance(key, str):
            return key
        name = getattr(key, "name", None)
        if isinstance(name, str):
            return name
        from ..relation import Relation

        if isinstance(key, Relation) and (recipe := _meta(key).recipe) is not None:
            return recipe.rpartition(".")[2]
        return None

    def __getitem__(self, key: Any) -> V:
        resolved = self._key(key)
        if resolved is None:
            raise KeyError(key)
        return self._data[resolved]

    def __contains__(self, key: object) -> bool:
        resolved = self._key(key)
        return resolved is not None and resolved in self._data

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)


def _noted[**P](cite: Callable[P, Citation]) -> Callable[P, Citation]:
    """A unit's cite method that tells the unit's run about each citation it makes (a held row keeps them readable)."""
    @functools.wraps(cite)
    def noted(*args: P.args, **kwargs: P.kwargs) -> Citation:
        made = cite(*args, **kwargs)
        run = getattr(args[0], "_run", None)
        if run is not None:
            bucket_ref = getattr(run, "bucket", None)
            resolver = getattr(run, "resolver", None)
            if resolver is not None and made._bucket is None:
                made = dataclasses.replace(made, _bucket=weakref.ref(resolver))
            if isinstance(bucket_ref, weakref.ref):
                if made._bucket is None:
                    made = dataclasses.replace(made, _bucket=bucket_ref)
                live_bucket = bucket_ref()
                if live_bucket is not None and made._bucket_id is None:
                    made = dataclasses.replace(made, _bucket_id=getattr(live_bucket, "core", live_bucket).bucket_id)
            elif bucket_ref is not None and made._bucket_id is None:
                made = dataclasses.replace(made, _bucket_id=getattr(bucket_ref, "core", bucket_ref).bucket_id)
            note = getattr(run, "note_cite", None)
            if note is not None:
                note(made)
        return made
    return noted


class Unit:
    __slots__ = ("ref", "_run", "_using", "_prior", "_using_sig", "_usage")

    ref: str
    _run: Any
    _using: list[list[dict[str, Any]]]
    _prior: Any
    _using_sig: str
    _usage: Any   # token usage the tool reported for this unit's call; unset until the call returns

    @property
    def using(self) -> Mapping[Any, list[dict[str, Any]]]:
        """{layer: [that layer's current results for this unit]}"""
        return _NameMap(dict(zip(self._run.using, self._using, strict=True)))

    @property
    def reference(self) -> Mapping[Any, Any]:
        ref_map: Mapping[str, Any] = self._run.reference_for(self)
        return _NameMap(ref_map)

    def reference_rows(self, relation: Any) -> list[Row]:
        """Return rows of a declared `reference` table or layer as citable `Row` units."""
        key = _NameMap._key(relation)
        if key is None:
            raise KeyError(relation)
        rows: list[Row] = self._run.reference_rows(self, key)
        return rows

    def reference_row(self, relation: Any, unit_ref: str) -> Row:
        """Return one row of a declared `reference` table or layer by `unit_ref` as a citable `Row` unit."""
        key = _NameMap._key(relation)
        if key is None:
            raise KeyError(relation)
        row: Row = self._run.reference_row(self, key, unit_ref)
        return row

    def evidence(self, layer: Any, result_ref: str) -> list[str]:
        """Citation refs attached in `<layer>_evidence` for `result_ref` on a declared `reference` layer."""
        key = _NameMap._key(layer)
        if key is None:
            return []
        cites: list[str] = self._run.reference_evidence(key, result_ref)
        return cites

    def failure(self, message: str) -> Result:
        """Fail only this unit in a batch. A later run retries it."""
        result = self.result()
        result.failure_message = str(message)
        return result

    def result(self, **values: Any) -> Result:
        result = Result(values)
        result.unit_ref = self.ref
        return result

    def new_document(
        self,
        data: bytes | bytearray | memoryview | str | Path,
        name: str | None = None,
        cite: Citation | None = None,
    ) -> Document:
        return Document(self, "new", data=data, name=name, cite=cite)

    def _source_name(self) -> str:
        if isinstance(self, Row):
            return self._shape.relation
        file_name = getattr(self, "file", None)
        return str(file_name) if isinstance(file_name, str) else self.ref.partition(":")[0]

    @_noted
    def cite_location(
        self,
        location: Any,
        *,
        quote: str | None = None,
        label: str | None = None,
        meta: Mapping[str, Any] | None = None,
    ) -> Citation:
        """Create a citation pointing at a registered plugin (or custom) location on this unit."""
        path = getattr(self, "path", None)
        path_str = path if isinstance(path, str) else None
        target_ref = self.ref
        if isinstance(self, File) and isinstance(location, (TextSpan, Box)) and location.page is not None:
            if type(location.page) is not int or not 1 <= location.page <= (self.page_count or 0):
                raise LaceleafError("citation_mismatch", f"{self.file!r} has no page {location.page!r}")
            target_ref = page_ref(self.ref, location.page)
        elif isinstance(self, Page) and isinstance(location, (TextSpan, Box)):
            if location.page is not None and location.page != self.number:
                raise LaceleafError("citation_mismatch", f"this unit is page {self.number}, not page {location.page}")
            if location.page is None:
                location = (
                    Box(location.x0, location.y0, location.x1, location.y1, page=self.number, width=location.width, height=location.height)
                    if isinstance(location, Box)
                    else TextSpan(location.start, location.end, field=location.field, page=self.number, spans=location.spans)
                )
        if isinstance(location, Box) and (location.width is None or location.height is None) and path_str and Path(path_str).is_file():
            bw, bh = (
                page_size(path_str, location.page)
                if location.page is not None
                else (image_size(path_str) if Path(path_str).suffix.lower() in IMAGE_SUFFIXES else (None, None))
            )
            if bw is not None or bh is not None:
                location = Box(
                    location.x0, location.y0, location.x1, location.y1,
                    page=location.page, width=location.width if location.width is not None else bw,
                    height=location.height if location.height is not None else bh,
                )
        return _location_cite(
            target_ref,
            self._source_name(),
            location,
            quote=quote,
            path=path_str,
            label=label,
            meta=meta,
            parent=self._parent(),
            # a whole page names its page only through its ref, which `b.read` parses the same way
            page=self.number if isinstance(self, Page) and isinstance(location, WholeFile) else None,
        )

    def _parent(self) -> str | None:
        """The citation a citation into this unit chains through: a row's own source citation; None for others."""
        return None


_ROW_SYSTEM_FIELDS: frozenset[str] = frozenset({
    "unit_ref",
    "input_unit_ref",
    "cite",
    "made_by",
    "key",
    "_laceleaf_attempt",
    "_laceleaf_hash",
})


def schema_text_fields(
    schema: pa.Schema,
    names: Sequence[str],
    *,
    exclude: Sequence[str] = (),
) -> tuple[str, ...]:
    """Return user text columns in `names` whose Arrow type is string/large_string, excluding Laceleaf system columns."""
    skip = _ROW_SYSTEM_FIELDS | set(exclude)
    out: list[str] = []
    for name in names:
        if name in skip:
            continue
        idx = schema.get_field_index(name)
        if idx >= 0:
            dtype = schema.field(idx).type
            if pa.types.is_string(dtype) or pa.types.is_large_string(dtype) or pa.types.is_string_view(dtype):
                out.append(name)
    return tuple(out)


class Shape:
    """What the rows of one stream have in common."""

    __slots__ = ("relation", "names", "index", "cites", "text_fields")

    relation: str
    names: list[str]
    index: dict[str, int]
    cites: tuple[str, ...]
    text_fields: tuple[str, ...] | None

    def __init__(
        self,
        relation: str,
        names: Sequence[str],
        cites: tuple[str, ...] = (),
        text_fields: tuple[str, ...] | None = None,
    ) -> None:
        self.relation, self.names, self.cites = relation, list(names), cites
        self.index = {name: i for i, name in enumerate(self.names)}
        self.text_fields = tuple(text_fields) if text_fields is not None else None


def format_cell(value: Any) -> str:
    """Deterministic text representation of a non-null table cell for whole-cell or span citations."""
    if isinstance(value, str):
        return value
    if hasattr(value, "isoformat") and callable(value.isoformat):
        return str(value.isoformat())
    return str(value)


class Row(Unit):
    """A table row, or a layer result being run over. Reads like a dict."""

    __slots__ = ("_shape", "_values")

    _shape: Shape
    _values: tuple[Any, ...]

    def __getitem__(self, name: str) -> Any:
        return self._values[self._shape.index[name]]

    def get(self, name: str, default: Any = None) -> Any:
        idx = self._shape.index.get(name)
        return default if idx is None else self._values[idx]

    def keys(self) -> list[str]:
        return list(self._shape.names)

    def values(self) -> list[Any]:
        return list(self._values)

    def items(self) -> list[tuple[str, Any]]:
        return list(zip(self._shape.names, self._values, strict=True))

    def __iter__(self) -> Iterator[str]:
        return iter(self._shape.names)

    def __len__(self) -> int:
        return len(self._shape.names)

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and name in self._shape.index

    def __repr__(self) -> str:
        return f"Row({self.ref!r}, {dict(self.items())!r})"

    def _parent(self) -> str | None:
        return row_parent(self._shape.cites, dict(self.items()))

    def _text_fields(self) -> tuple[str, ...]:
        if self._shape.text_fields is not None:
            return self._shape.text_fields
        skip = _ROW_SYSTEM_FIELDS | set(self._shape.cites)
        return tuple(
            name
            for name, val in zip(self._shape.names, self._values, strict=True)
            if name not in skip and isinstance(val, str)
        )

    @_noted
    def cite(
        self,
        quote: str | None = None,
        *,
        field: str | None = None,
        at: int | None = None,
        start: int | None = None,
        end: int | None = None,
        page: int | None = None,
        spans: Sequence[tuple[int, int]] | None = None,
        location: Any = None,
        label: str | None = None,
        meta: Mapping[str, Any] | None = None,
    ) -> Citation:
        """Cite this row as a whole, or a span of one of its columns. `spans=` takes several pieces of it, as `Page.cite` does.

        `row.cite(quote, field="text")`: `field=` is needed only when the row has more than one text column. The quote
        must match the stored text in case and characters; any run of whitespace matches any run, and `replace-\\nment`
        matches `replacement`. A quote found more than once raises `citation_ambiguous` until `at=` gives its start
        offset: `m = re.search(r"Total\\s+\\$[\\d,]+", row["text"]); row.cite(m.group(0), field="text", at=m.start())`.
        """
        if location is not None:
            if any(v is not None for v in (field, at, start, end, page, spans)):
                raise LaceleafError("citation_mismatch", "location= cannot be combined with text-span arguments")
            return self.cite_location(location, quote=quote, label=label, meta=meta)
        if page is not None:
            raise LaceleafError("citation_mismatch", "row citations do not accept page=")
        if field is None:
            text_fields = self._text_fields()
            if len(text_fields) == 1:
                field = text_fields[0]
            elif all(v is None for v in (quote, at, start, end, spans)):
                return self.cite_location(WholeUnit(), label=label, meta=meta)
            elif len(text_fields) == 0:
                raise LaceleafError(
                    "citation_mismatch",
                    "row has no text columns; pass field= to name a column (or location=)",
                )
            else:
                cols_desc = ", ".join(repr(c) for c in text_fields)
                raise LaceleafError(
                    "citation_mismatch",
                    f"row has multiple text columns ({cols_desc}); pass field= to say which column to cite",
                )
        elif not isinstance(field, str) or field not in self._shape.index:
            raise LaceleafError("citation_mismatch", f"field= must name one of this row's columns, got {field!r}")
        raw = self[field]
        if raw is None:
            raise LaceleafError("citation_mismatch", f"cannot cite {field!r}: value is null")
        text = raw if isinstance(raw, str) else format_cell(raw)
        return _span_cite(
            self.ref, self._shape.relation, text, quote, field=field, at=at, start=start, end=end, spans=spans,
            label=label, meta=meta, parent=self._parent(),
        )


class Selection(Unit):
    """What one call of a selection tool (`@laceleaf.tool(input="selection")`) takes: every selected unit, or the
    units of one group of `run(..., group_by=)`. `group_key` is the group's value (a tuple for several columns; None
    when ungrouped) and `keys` its values by column. Iterating `rows` (or `units`, or the selection itself)
    reads the members again each time, a bounded batch at a time."""

    __slots__ = ("group_key", "keys", "_count", "_members")

    group_key: Any
    keys: Mapping[str, Any]
    _count: int
    _members: Any   # run._Members: streams this call's units, its relation and its using rows

    def __len__(self) -> int:
        return self._count

    def __iter__(self) -> Iterator[Unit]:
        return iter(self._members.units())

    @property
    def rows(self) -> _MemberList:
        return _MemberList(self)

    units = rows

    def __getitem__(self, index: int) -> Unit:
        return self.rows[index]

    @property
    def relation(self) -> Any:
        """The members' rows as a DuckDB relation, for SQL over the selection."""
        return self._members.relation()

    @property
    def using(self) -> Mapping[Any, list[dict[str, Any]]]:
        """The `using=` layers' results for the members, by layer."""
        return _NameMap(self._members.using())

    def __repr__(self) -> str:
        return f"Selection({self.ref!r}, group_key={self.group_key!r}, rows={self._count})"


class _MemberList(Sequence[Unit]):
    """A selection's members: streamed on each iteration, read into memory only when indexed."""

    __slots__ = ("_selection", "_list")

    def __init__(self, selection: Selection) -> None:
        self._selection = selection
        self._list: list[Unit] | None = None

    def __len__(self) -> int:
        return self._selection._count

    def __iter__(self) -> Iterator[Unit]:
        return iter(self._selection._members.units())

    @overload
    def __getitem__(self, index: int) -> Unit: ...
    @overload
    def __getitem__(self, index: slice) -> list[Unit]: ...
    def __getitem__(self, index: int | slice) -> Unit | list[Unit]:
        if self._list is None:
            self._list = list(self)
        return self._list[index]


class Page(Unit):
    """One PDF page, as the input to a tool you run with `b.run(tool, over=b.pages("files"), into="name")`.

    To get the text of every page, use `laceleaf_tools.read_pages(b, "files")` and `b["page_text"]`; see help(laceleaf).
    """

    __slots__ = ("file", "path", "number", "page_count")

    file: str
    path: str
    number: int
    page_count: int

    def text(self) -> str:
        """The page's text layer, extracted when first asked for."""
        return page_text(self.path, self.number)

    def ocr_gate(self, *, min_chars: int = 1) -> OcrGateDecision:
        """Inspect this page's embedded text and raster image coverage to decide whether OCR is needed."""
        if isinstance(min_chars, bool) or not isinstance(min_chars, int) or min_chars < 0:
            raise LaceleafError("invalid_argument", "min_chars must be a non-negative integer")
        path = ensure(self.path)
        decision = blob_fact(
            path, self.number, f"ocr_gate:{min_chars}", lambda: pdf_page_ocr_gate(path, self.number, min_chars=min_chars)
        )
        blob_fact(path, self.number, "text", lambda: decision.text)
        return decision

    def has_text(self, *, min_chars: int = 1) -> bool:
        """Whether this page already has usable embedded text without running OCR."""
        return not self.ocr_gate(min_chars=min_chars).needs_ocr

    def chars(self) -> tuple[PageChar, ...]:
        """Each non-whitespace char of `text()` with its offset, box and font size, in text order.

        `cite(start=, end=)` takes the same offsets. Whitespace and the line breaks PDFium inserts have no record. Invisible text, such as an OCR text layer
        (render mode 3), is included with its boxes. Boxes use the same normalized top-left coordinates as
        `Citation.highlights()`, and `size` is the font size as drawn, in points.
        """
        return blob_fact(self.path, self.number, "chars", lambda: pdf_page_chars(ensure(self.path), self.number))

    def rects(self) -> tuple[Box, ...]:
        """The bounding box of each vector path drawn on the page (rules, underlines, strike lines, cell borders).

        Boxes use the same coordinates as `chars()`. Fill color and visibility are not checked.
        """
        return blob_fact(self.path, self.number, "rects", lambda: pdf_page_rects(ensure(self.path), self.number))

    def image(self, dpi: int = 150) -> Any:
        """The page rendered to a PIL image at `dpi`. Safe to call from a tool run with `parallel=N`: rendering
        holds the same process-wide PDFium lock as laceleaf's own PDF reads."""
        if isinstance(dpi, bool) or not isinstance(dpi, int) or not 1 <= dpi <= 1200:
            raise LaceleafError("invalid_argument", "dpi must be an integer from 1 to 1200")
        return render_pdf_page_image(ensure(self.path), self.number, dpi)

    def __repr__(self) -> str:
        return f"Page({self.ref!r}, {self.file!r}, {self.number} of {self.page_count})"

    @_noted
    def cite(
        self,
        quote: str | None = None,
        *,
        bbox: Sequence[float] | None = None,
        at: int | None = None,
        start: int | None = None,
        end: int | None = None,
        field: str | None = None,
        page: int | None = None,
        spans: Sequence[tuple[int, int]] | None = None,
        location: Any = None,
        label: str | None = None,
        meta: Mapping[str, Any] | None = None,
    ) -> Citation:
        """Cite this page: by `quote`, by `start=`/`end=` offsets into `text()`, by `bbox=`, or by `spans=`.

        `spans=[(s1, e1), (s2, e2), ...]` cites several pieces of `text()` as one citation, such as a phrase that
        wraps onto the next printed line past a margin line number. The pieces must be non-empty, inside the text,
        in text order and apart (neither overlapping nor touching); anything else raises `citation_mismatch`.
        The quote is the pieces' text joined by a single space, and `highlights()` covers only the pieces.
        A single piece is the same citation as `start=`/`end=`.
        """
        if location is not None:
            if any(v is not None for v in (bbox, at, start, end, field, page, spans)):
                raise LaceleafError("citation_mismatch", "location= cannot be combined with bbox or text-span arguments")
            return self.cite_location(location, quote=quote, label=label, meta=meta)
        if page is not None and (type(page) is not int or page != self.number):
            raise LaceleafError("citation_mismatch", f"this unit is page {self.number}, not page {page}")
        if bbox is not None:
            size = page_size(self.path, self.number)
            return _bbox_cite(
                self.ref, self.file, self.number, self.path, size, quote, bbox, (field, at, start, end, spans),
                label=label, meta=meta,
            )
        return _span_cite(
            self.ref, self.file, self.text(), quote, page=self.number, path=self.path,
            at=at, start=start, end=end, spans=spans, label=label, meta=meta,
        )


class File(Unit):
    """A whole file, as the input to a tool you run with `b.run(tool, over="files", into="name")`.

    Text files are cited by `quote=` (or `start=`/`end=`); PDFs by `page=`; images by `bbox=` or whole; media files by
    `t0=`/`t1=`; any other format whole, with `f.cite()`.
    """

    __slots__ = ("file", "path", "page_count", "duration", "added_at", "error", "kind", "mime")

    file: str
    path: str
    page_count: int | None
    duration: float | None
    added_at: datetime.datetime | None
    error: str | None
    kind: str | None
    mime: str | None

    def text(self, page: int | None = None) -> str:
        """A text file's whole text, or the text of a PDF's pages.

        Text is decoded as `laceleaf_tools.plain_text` and `html_text` decode it (a BOM, UTF-8, a detected legacy
        codec such as Shift_JIS, then cp1252 with undefined bytes replaced), newlines as stored.
        """
        if page is None and (self.kind == "text" or (self.mime or "").lower() in ("text/plain", "text/markdown")):
            return file_text(self.path)
        pages = [page] if page is not None else range(1, (self.page_count or 0) + 1)
        return "\n".join(page_text(self.path, n) for n in pages)

    def image(self) -> Any:
        """An image file loaded as an upright PIL image with EXIF orientation applied."""
        if self.kind != "image" and Path(self.path).suffix.lower() not in IMAGE_SUFFIXES:
            raise LaceleafError("invalid_argument", f"{self.file!r} is not an image file")
        return open_oriented_image(ensure(self.path))

    def __repr__(self) -> str:
        return f"File({self.ref!r}, {self.file!r})"

    def page(self, number: int) -> Page:
        """Page `number` of this file, as a page unit."""
        if type(number) is not int or not 1 <= number <= (self.page_count or 0):
            raise LaceleafError("invalid_argument", f"{self.file!r} has no page {number!r}")
        page = Page.__new__(Page)
        page.ref, page._run, page._using, page._prior = page_ref(self.ref, number), self._run, self._using, self._prior
        page._using_sig, page.file, page.path = self._using_sig, self.file, self.path
        page.number, page.page_count = number, self.page_count or 0
        return page

    def pages(self, first: int | None = None, last: int | None = None) -> Iterator[Page] | Document:
        """With no arguments, this file's pages. With both, pages first..last as a new document."""
        if first is None and last is None:
            return (self.page(n) for n in range(1, (self.page_count or 0) + 1))
        return Document(self, "pages", first, last)

    def _cite_bbox(
        self,
        quote: str | None,
        page: int | None,
        bbox: Sequence[float],
        extras: tuple[object, ...],
        *,
        label: str | None = None,
        meta: Mapping[str, Any] | None = None,
    ) -> Citation:
        if self.page_count is not None:
            if type(page) is not int or not 1 <= page <= self.page_count:
                raise LaceleafError("citation_mismatch", "a bbox citation into a PDF file needs page= with one of its page numbers")
            size = page_size(self.path, page)
            return _bbox_cite(page_ref(self.ref, page), self.file, page, self.path, size, quote, bbox, extras, label=label, meta=meta)
        if self.kind == "image" or Path(self.path).suffix.lower() in IMAGE_SUFFIXES:
            if page is not None:
                raise LaceleafError("citation_mismatch", "an image bbox citation does not take page=")
            return _bbox_cite(self.ref, self.file, None, self.path, image_size(self.path), quote, bbox, extras, label=label, meta=meta)
        raise LaceleafError("citation_mismatch", f"bbox citations are only supported for PDF pages and images, not {self.file!r}")

    @_noted
    def cite(
        self,
        quote: str | None = None,
        *,
        page: int | None = None,
        bbox: Sequence[float] | None = None,
        t0: float | None = None,
        t1: float | None = None,
        at: int | None = None,
        start: int | None = None,
        end: int | None = None,
        field: str | None = None,
        spans: Sequence[tuple[int, int]] | None = None,
        location: Any = None,
        label: str | None = None,
        meta: Mapping[str, Any] | None = None,
    ) -> Citation:
        """Cite this file. `spans=` with `page=` cites several pieces of that page's text, as `Page.cite` does."""
        if location is not None:
            if any(v is not None for v in (page, bbox, t0, t1, at, start, end, field, spans)):
                raise LaceleafError("citation_mismatch", "location= cannot be combined with page, bbox, time-range, or span arguments")
            return self.cite_location(location, quote=quote, label=label, meta=meta)
        if self.duration is not None:
            if bbox is not None:
                raise LaceleafError("citation_mismatch", "bbox citations are only supported for PDF pages and images")
            return _time_cite(
                self.ref, self.file, self.duration, (0.0, self.duration), quote, (t0, t1),
                (field, at, start, end, page, spans), path=self.path, label=label, meta=meta,
            )
        if bbox is not None:
            return self._cite_bbox(quote, page, bbox, (t0, t1, at, start, end, field, spans), label=label, meta=meta)
        if t0 is not None or t1 is not None:
            raise LaceleafError("citation_mismatch", "this file has no duration, so a time range cannot be cited")
        if (quote, at, start, end, page, field, spans) == (None,) * 7:
            return _whole_file_cite(self.ref, self.file, self.path, label=label, meta=meta)
        if spans is not None and page is None:
            raise LaceleafError("citation_mismatch", "spans= cites pieces of a PDF page's text; pass page= as well")
        if self.kind == "text" and page is None and field in (None, "text"):
            return _span_cite(self.ref, self.file, self.text(), quote, field="text", path=self.path,
                              at=at, start=start, end=end, label=label, meta=meta)
        if type(page) is not int or not 1 <= page <= (self.page_count or 0):
            raise LaceleafError("citation_mismatch", "a citation into a file needs page= with one of its page numbers")
        return _span_cite(
            page_ref(self.ref, page), self.file, page_text(self.path, page), quote,
            page=page, path=self.path, at=at, start=start, end=end, spans=spans, label=label, meta=meta,
        )


class Clip(Unit):
    """A consecutive time window `[t0, t1)` of a media file."""

    __slots__ = ("file", "path", "t0", "t1", "step", "duration", "file_duration", "_file_ref")

    file: str
    path: str
    t0: float
    t1: float
    step: float
    duration: float
    file_duration: float
    _file_ref: str

    def __repr__(self) -> str:
        return f"Clip({self.ref!r}, {self.file!r}, {self.t0}-{self.t1})"

    def _repr_html_(self) -> str:
        """`display(clip)` in Jupyter or marimo: a player for `[t0, t1)` with the audio inline, needing no server."""
        from . import display

        visual = display._visual_module()
        if visual is None:
            return f"<pre>{html.escape(repr(self))}</pre>"
        markup: str = visual.render_clip(self).markup
        return markup

    @_noted
    def cite(
        self,
        quote: str | None = None,
        *,
        t0: float | None = None,
        t1: float | None = None,
        field: str | None = None,
        at: int | None = None,
        start: int | None = None,
        end: int | None = None,
        page: int | None = None,
        location: Any = None,
        label: str | None = None,
        meta: Mapping[str, Any] | None = None,
    ) -> Citation:
        if location is not None:
            if any(v is not None for v in (t0, t1, field, at, start, end, page)):
                raise LaceleafError("citation_mismatch", "location= cannot be combined with time-range or span arguments")
            return self.cite_location(location, quote=quote, label=label, meta=meta)
        return _time_cite(
            self._file_ref, self.file, self.file_duration, (self.t0, self.t1), quote, (t0, t1),
            (field, at, start, end, page), path=self.path, label=label, meta=meta,
        )


class Chunk(Unit):
    """The window `[char_start, char_end)` (code points) of field `field` of a parent unit: a text file's text, or
    a table or layer row's column. `text` is that window; `cite()` cites it, or a span of it, in the parent."""

    __slots__ = ("parent_ref", "field", "char_start", "char_end", "text", "source", "path", "keys")

    parent_ref: str
    field: str
    char_start: int
    char_end: int
    text: str
    source: str
    path: str | None
    keys: dict[str, Any]   # the parent's source keys (a table row's key, a layer row's own keys, a file's name)

    def __repr__(self) -> str:
        return f"Chunk({self.ref!r}, {self.field}[{self.char_start}:{self.char_end}])"

    @_noted
    def cite(
        self,
        quote: str | None = None,
        *,
        at: int | None = None,
        start: int | None = None,
        end: int | None = None,
        label: str | None = None,
        meta: Mapping[str, Any] | None = None,
    ) -> Citation:
        """Cite the chunk, a `quote` in it, or `[start, end)` of it, as a span of the parent's field. Offsets are
        into the chunk's text; the citation holds them as offsets into the parent's."""
        rel_start, rel_end = locate(self.text, quote, at, start, end)
        span_start, span_end = rel_start + self.char_start, rel_end + self.char_start
        meta_dict = dict(meta) if meta is not None else None
        return Citation(
            f"{self.parent_ref}#{self.field}:{span_start}-{span_end}{_extra_ref_tag(label, meta_dict)}",
            self.parent_ref,
            self.source,
            TextSpan(span_start, span_end, field=self.field),
            quote=self.text[rel_start:rel_end],
            _path=self.path,
            label=label,
            meta=meta_dict,
        )


def _validate_region_text_span(
    path: str,
    page: int,
    region_box: Box,
    span: TextSpan,
    *,
    error_code: str = "invalid_argument",
) -> str:
    """Validate every piece of `span` is non-empty, in bounds, and has all non-whitespace chars inside `region_box`."""
    if span.page is not None and span.page != page:
        raise LaceleafError(error_code, f"this region is on page {page}, not page {span.page}")
    if span.field is not None:
        raise LaceleafError(error_code, f"PDF region text spans do not accept field={span.field!r}")
    full_text = page_text(path, page)
    all_chars = blob_fact(path, page, "chars", lambda: pdf_page_chars(ensure(path), page))
    in_offsets = {
        ch.offset
        for ch in all_chars
        if _box_contains_box(region_box, ch.box, eps=_REGION_CHAR_EPS)
    }
    text_len = len(full_text)
    for start, end in span.ranges:
        if start < 0 or end <= start or end > text_len:
            raise LaceleafError(
                error_code,
                f"text span [{start}, {end}) is empty or out of bounds for page {page} text length {text_len}",
            )
        non_ws = [idx for idx in range(start, end) if not full_text[idx].isspace()]
        if not non_ws:
            raise LaceleafError(
                error_code,
                f"text span [{start}, {end}) has no non-whitespace characters inside region box {region_box.rect!r}",
            )
        if any(idx not in in_offsets for idx in non_ws):
            raise LaceleafError(
                error_code,
                f"text span [{start}, {end}) extends outside region box {region_box.rect!r}",
            )
    return full_text


class Region(Unit):
    """A 2D spatial region binding a normalized `Box` to a specific PDF page or standalone image file."""

    __slots__ = ("file", "path", "page", "box", "page_count", "_file_ref", "_target_ref", "_parent_ref")

    file: str
    path: str
    page: int | None
    box: Box
    page_count: int | None
    _file_ref: str
    _target_ref: str
    _parent_ref: str

    @property
    def unit_ref(self) -> str:
        return self.ref

    @property
    def x0(self) -> float:
        return self.box.x0

    @property
    def y0(self) -> float:
        return self.box.y0

    @property
    def x1(self) -> float:
        return self.box.x1

    @property
    def y1(self) -> float:
        return self.box.y1

    def _surface_size(self) -> tuple[float | None, float | None]:
        if self.box.width is not None and self.box.height is not None:
            return (self.box.width, self.box.height)
        if self.page is not None:
            return page_size(self.path, self.page)
        return image_size(self.path)

    def image(self, dpi: int = 150) -> Any:
        """Render the visible oriented PDF page at `dpi` (or EXIF-transposed standalone image) and return only the cropped pixels."""
        if isinstance(dpi, bool) or not isinstance(dpi, int) or not 1 <= dpi <= 1200:
            raise LaceleafError("invalid_argument", "dpi must be an integer from 1 to 1200")
        resolved = str(ensure(self.path))
        full = render_pdf_page_image(resolved, self.page, dpi) if self.page is not None else open_oriented_image(resolved)
        w, h = full.size
        return full.crop(_crop_pixel_bounds(w, h, self.box))

    def chars(self) -> tuple[PageChar, ...]:
        """Embedded PDF characters whose boxes fall strictly inside this region, in text order (empty for standalone images)."""
        page = self.page
        if page is None:
            return ()
        all_chars = blob_fact(self.path, page, "chars", lambda: pdf_page_chars(ensure(self.path), page))
        return tuple(ch for ch in all_chars if _box_contains_box(self.box, ch.box, eps=_REGION_CHAR_EPS))

    def _text_with_map(self) -> tuple[str, list[int | None]]:
        """In-region embedded PDF text and per-character offsets into the full page's `text()` (`None` for synthetic separators)."""
        if self.page is None:
            return "", []
        in_chars = self.chars()
        if not in_chars:
            return "", []
        full_text = page_text(self.path, self.page)
        parts: list[str] = []
        offsets: list[int | None] = []
        for idx, ch in enumerate(in_chars):
            if idx > 0:
                prev = in_chars[idx - 1]
                gap = full_text[prev.offset + 1 : ch.offset]
                if all(c.isspace() for c in gap):
                    parts.append(gap)
                    offsets.extend(range(prev.offset + 1, ch.offset))
                else:
                    line_h = max(prev.box.y1 - prev.box.y0, ch.box.y1 - ch.box.y0)
                    sep = "\n" if abs(ch.box.y0 - prev.box.y0) > 0.5 * line_h else " "
                    parts.append(sep)
                    offsets.append(None)
            parts.append(ch.char)
            offsets.append(ch.offset)
        return "".join(parts), offsets

    @staticmethod
    def _map_span_to_page(r_start: int, r_end: int, offsets: Sequence[int | None]) -> tuple[tuple[int, int], ...]:
        pieces: list[tuple[int, int]] = []
        cur_start: int | None = None
        cur_end: int | None = None
        for idx in range(r_start, r_end):
            orig = offsets[idx]
            if orig is None:
                if cur_start is not None and cur_end is not None:
                    pieces.append((cur_start, cur_end))
                    cur_start = cur_end = None
                continue
            if cur_start is None:
                cur_start = orig
                cur_end = orig + 1
            elif orig == cur_end:
                cur_end = orig + 1
            else:
                assert cur_end is not None
                pieces.append((cur_start, cur_end))
                cur_start = orig
                cur_end = orig + 1
        if cur_start is not None and cur_end is not None:
            pieces.append((cur_start, cur_end))
        return tuple(pieces)

    def text(self) -> str:
        """Embedded PDF text strictly inside `self.box` (empty string for standalone image files)."""
        return self._text_with_map()[0]

    def __repr__(self) -> str:
        return f"Region({self.ref!r}, {self.file!r}, page={self.page!r}, box={self.box.rect!r})"

    @_noted
    def cite_location(
        self,
        location: Any,
        *,
        quote: str | None = None,
        label: str | None = None,
        meta: Mapping[str, Any] | None = None,
    ) -> Citation:
        """Create a citation at an explicit full-page/full-image `Box` or `TextSpan` bounded within `self.box`."""
        if isinstance(location, Box):
            if location.page is not None and location.page != self.page:
                if self.page is None:
                    raise LaceleafError(
                        "invalid_argument",
                        f"image region {self.file!r} cannot cite page {location.page!r}",
                    )
                raise LaceleafError(
                    "invalid_argument",
                    f"this region is on page {self.page}, not page {location.page}",
                )
            if not _box_contains_box(self.box, location, eps=_REGION_STRICT_EPS):
                raise LaceleafError(
                    "invalid_argument",
                    f"citation box {location.rect!r} extends outside region box {self.box.rect!r}",
                )
            bw, bh = self._surface_size()
            norm_box = Box(
                location.x0,
                location.y0,
                location.x1,
                location.y1,
                page=self.page,
                width=location.width if location.width is not None else bw,
                height=location.height if location.height is not None else bh,
            )
            return _location_cite(
                self._target_ref, self.file, norm_box, quote=quote, path=self.path, label=label, meta=meta,
            )
        if isinstance(location, TextSpan):
            if self.page is None:
                raise LaceleafError("invalid_argument", "image regions do not support text-span citations")
            full_text = _validate_region_text_span(
                self.path, self.page, self.box, location, error_code="invalid_argument",
            )
            if location.spans is not None:
                return _span_cite(
                    self._target_ref, self.file, full_text, quote, page=self.page, path=self.path,
                    spans=location.spans, label=label, meta=meta,
                )
            return _span_cite(
                self._target_ref, self.file, full_text, quote, page=self.page, path=self.path,
                start=location.start, end=location.end, label=label, meta=meta,
            )
        raise LaceleafError(
            "invalid_argument",
            f"region citations only accept Box or TextSpan locations bounded within the region, not {type(location).__name__}",
        )

    def _cite_text_span(
        self,
        quote: str | None,
        *,
        at: int | None,
        start: int | None,
        end: int | None,
        spans: Sequence[tuple[int, int]] | None,
        label: str | None,
        meta: Mapping[str, Any] | None,
    ) -> Citation:
        if self.page is None:
            raise LaceleafError("invalid_argument", "image regions do not have embedded text to cite by span")
        reg_text, offsets = self._text_with_map()
        if spans is not None:
            if any(v is not None for v in (at, start, end)):
                raise LaceleafError("citation_mismatch", "spans= cannot be combined with at=, start= or end=")
            located = locate_pieces(reg_text, quote, spans)
            all_pieces = tuple(
                p for r_s, r_e in located.ranges for p in self._map_span_to_page(r_s, r_e, offsets)
            )
        else:
            r_s, r_e = locate(reg_text, quote, at, start, end)
            all_pieces = self._map_span_to_page(r_s, r_e, offsets)
        if not all_pieces:
            raise LaceleafError("citation_mismatch", "matched span has no mapped characters on the page")
        full_text = page_text(self.path, self.page)
        if len(all_pieces) == 1:
            ps, pe = all_pieces[0]
            return _span_cite(
                self._target_ref, self.file, full_text, full_text[ps:pe], page=self.page, path=self.path,
                start=ps, end=pe, label=label, meta=meta,
            )
        return _span_cite(
            self._target_ref, self.file, full_text, None, page=self.page, path=self.path,
            spans=all_pieces, label=label, meta=meta,
        )

    @_noted
    def cite(  # noqa: PLR0913
        self,
        quote: str | None = None,
        *,
        bbox: Sequence[float] | None = None,
        at: int | None = None,
        start: int | None = None,
        end: int | None = None,
        spans: Sequence[tuple[int, int]] | None = None,
        location: Any = None,
        label: str | None = None,
        meta: Mapping[str, Any] | None = None,
    ) -> Citation:
        """Emit a `Citation` rooted on the original PDF `Page` or standalone image `File`.

        - With `bbox=[bx0, by0, bx1, by1]` (crop-local `[0, 1]`), affinely remaps into full-page/full-image
          coordinates bounded within `self.box`.
        - With no sub-box and no span arguments, cites `self.box` directly on the original page or image.
        - With `start=`/`end=`/`at=`/`spans=`, maps offsets from `region.text()` to exact full-page `TextSpan`
          offsets on the original PDF page.
        """
        if location is not None:
            if any(v is not None for v in (bbox, at, start, end, spans)):
                raise LaceleafError("citation_mismatch", "location= cannot be combined with bbox or text-span arguments")
            return self.cite_location(location, quote=quote, label=label, meta=meta)
        if bbox is not None:
            remapped = _remap_box(self.box, bbox)
            return _bbox_cite(
                self._target_ref, self.file, self.page, self.path, self._surface_size(), quote, remapped,
                (at, start, end, spans), label=label, meta=meta,
            )
        if any(v is not None for v in (at, start, end, spans)):
            return self._cite_text_span(
                quote, at=at, start=start, end=end, spans=spans, label=label, meta=meta,
            )
        return _bbox_cite(
            self._target_ref, self.file, self.page, self.path, self._surface_size(), quote, self.box.rect,
            (), label=label, meta=meta,
        )


class PluginUnit(Unit):
    """A sub-unit enumerated from a file by a registered unit adapter plugin (e.g. a GeoPackage feature)."""

    __slots__ = ("file", "path", "kind", "unit_id", "data", "_file_ref")

    file: str
    path: str
    kind: str
    unit_id: str
    data: dict[str, Any]
    _file_ref: str

    def __getitem__(self, key: str) -> Any:
        return self.data[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.data.get(key, default)

    def __repr__(self) -> str:
        return f"PluginUnit({self.ref!r}, {self.file!r}, {self.kind}:{self.unit_id})"

    @_noted
    def cite(
        self,
        quote: str | None = None,
        *,
        location: Any = None,
        label: str | None = None,
        meta: Mapping[str, Any] | None = None,
    ) -> Citation:
        if location is None:
            if quote is not None:
                raise LaceleafError("citation_mismatch", "whole-unit citations without location= do not carry a quote")
            return _whole_file_cite(self.ref, self.file, self.path, label=label, meta=meta)
        return self.cite_location(location, quote=quote, label=label, meta=meta)


class Batch(list[Any]):
    """The units of one `batch=` call. `using[layer]` is one Arrow table for the whole batch."""

    __slots__ = ("using", "_run")

    using: _BatchUsing
    _run: Any

    def __init__(self, units: Sequence[Any], run: Any) -> None:
        super().__init__(units)
        self.using = _BatchUsing(self, run)
        self._run = run

    @property
    def reference(self) -> dict[str, Any]:
        ref_map: dict[str, Any] = self._run.reference
        return ref_map


class _BatchUsing(Mapping[str, pa.Table]):
    def __init__(self, batch: Batch, run: Any) -> None:
        self._batch, self._run = batch, run

    def __getitem__(self, layer: str) -> pa.Table:
        idx = self._run.using.index(layer) if layer in self._run.using else None
        if idx is None:
            raise KeyError(layer)
        rows = [row for unit in self._batch for row in unit._using[idx]]
        return pa.Table.from_pylist(rows, schema=self._run.using_schemas[idx])

    def __iter__(self) -> Iterator[str]:
        return iter(self._run.using)

    def __len__(self) -> int:
        return len(self._run.using)
