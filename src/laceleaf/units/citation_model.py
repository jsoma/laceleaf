"""Citation model, provenance chain caching, span location, and citation constructors."""
from __future__ import annotations

import dataclasses
import json
import math
import weakref
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn, cast

from .. import offline as offline_mod
from ..errors import LaceleafError
from ..media.blobs import IMAGE_SUFFIXES, check_linked, ensure, render_oriented_image_png, render_pdf_page_png
from ..schema import digest
from ..storage.catalog import freeze_json
from . import display, plugins
from .locations import (
    Box,
    Location,
    TextSpan,
    TimeRange,
    WholeFile,
    WholeUnit,
    _check_utf8,
    _parse_finite_float,
    find_normalized_spans,
    find_quote_spans,
)
from .pdf_geometry import _line_boxes, _pdf_span_highlights, _shift_into

if TYPE_CHECKING:
    from ..bucket import Bucket

type _ChainToken = tuple[int, int, int]


def _own_page(cite: Citation) -> int | None:
    """The page stored in the citation's own location, without following its chain."""
    return cite.location.page if isinstance(cite.location, (TextSpan, Box)) else None


def _is_closed_bucket(bucket: Any) -> bool:
    return bool(getattr(bucket, "_closed", False) or getattr(getattr(bucket, "core", None), "_closed", False))


def _chain_token(bucket: Any) -> _ChainToken | None:
    """Cache validation token for an open `Bucket` or `Core` at its current catalog revision."""
    if _is_closed_bucket(bucket):
        return None
    core = getattr(bucket, "core", bucket)
    try:
        with core._read_rev() as rev:
            return (id(core), 0, rev.revision)
    except Exception:
        return None


def _seed_chain_cache(citation: Citation, parents: tuple[Citation, ...], token: _ChainToken) -> None:
    """Populate `_chain_cache` on `citation` and its complete non-cyclic ancestors."""
    if citation.parent is not None and citation.parent != citation.ref:
        object.__setattr__(citation, "_chain_cache", (token, parents))
    for i, item in enumerate(parents):
        if item.parent is not None and item.parent != item.ref:
            object.__setattr__(item, "_chain_cache", (token, parents[i + 1 :]))


def _surface_from_chain(chain: Sequence[Citation]) -> Citation | None:
    """The first citation in `chain` into a file, when it is on a PDF page or an image; None otherwise."""
    for cite in chain:
        if cite._path is None:
            continue
        if _own_page(cite) is not None or (isinstance(cite.location, WholeFile) and cite._page is not None):
            return cite
        if isinstance(cite.location, (Box, WholeFile)) and Path(cite._path).suffix.lower() in IMAGE_SUFFIXES:
            return cite
        return None
    return None


class _NeedsRoundTrip(Exception):
    pass


def _plain_json(value: Any) -> Any:
    """Plain dicts and lists equal to `json.loads(json.dumps(value, sort_keys=True))`, keys sorted the same way.
    Raises `_NeedsRoundTrip` for anything only the JSON round trip normalizes or rejects: a scalar subclass, a
    non-finite float, a non-str key, or a type `json` cannot encode."""
    t = type(value)
    if value is None or t is str or t is int or t is bool or (t is float and math.isfinite(value)):
        return value
    if isinstance(value, dict):
        if not all(type(k) is str for k in value):
            raise _NeedsRoundTrip
        return {k: _plain_json(value[k]) for k in sorted(value)}
    if isinstance(value, (list, tuple)):
        return [_plain_json(v) for v in value]
    raise _NeedsRoundTrip


def _json_copy(value: Any, label: str) -> Any:
    """`json.loads(plugins.canonical_json(value, label))`, without the round trip when the value is already plain
    JSON (frozen meta and built-in location records are); the round trip still validates anything else."""
    try:
        return _plain_json(value)
    except _NeedsRoundTrip:
        return json.loads(plugins.canonical_json(value, label))


def _location_json(location: Any) -> tuple[str, Any]:
    """`(kind, record)` with the record as `json.loads` of `plugins.serialize_location`'s canonical JSON."""
    if isinstance(location, plugins.OpaqueLocation):
        return location.kind, _json_copy(location.payload, "location")
    spec = plugins.location_spec_for_instance(location)
    if spec is None:
        plugins.serialize_location(location)  # raises citation_mismatch for an unregistered location
        raise AssertionError("unreachable")
    return spec.kind, _json_copy(spec.to_record(location), f"{spec.kind} location")


def _validate_stored_location(
    location: Any,
    stored: tuple[str, int, str],
) -> tuple[str, int, str]:
    """Validate preserved `(kind, version, canonical_json)` against `location` and its registered plugin."""
    if not (isinstance(stored, tuple) and len(stored) == 3):
        raise LaceleafError("citation_mismatch", "invalid stored location metadata")
    s_kind, s_ver, s_json = stored
    if not isinstance(s_kind, str) or type(s_ver) is not int or s_ver < 1 or not isinstance(s_json, str):
        raise LaceleafError("citation_mismatch", "invalid stored location metadata")
    spec = plugins.location_spec_for_instance(location)
    if spec is None or spec.builtin or spec.kind != s_kind or s_ver not in spec.supported_versions:
        raise LaceleafError("citation_mismatch", f"stored location does not match {type(location).__name__}")
    try:
        data = json.loads(s_json)
    except (TypeError, ValueError):
        raise LaceleafError("citation_mismatch", "stored location payload is not valid JSON") from None
    if not isinstance(data, dict):
        raise LaceleafError("citation_mismatch", "stored location payload must be a JSON object")
    canon = plugins.canonical_json(data, f"{s_kind} location")
    if canon != s_json:
        raise LaceleafError("citation_mismatch", "stored location payload is not canonical JSON")
    try:
        decoded = spec.from_record(data, s_ver)
    except Exception:
        raise LaceleafError("citation_mismatch", "stored location payload cannot be decoded") from None
    if not isinstance(decoded, spec.cls):
        raise LaceleafError("citation_mismatch", "stored location payload does not match citation location")
    if decoded != location:
        if type(location).__eq__ is not object.__eq__:
            raise LaceleafError("citation_mismatch", "stored location payload does not match citation location")
        if plugins.canonical_json(spec.to_record(decoded), f"{s_kind} location") != plugins.canonical_json(
            spec.to_record(location), f"{s_kind} location"
        ):
            raise LaceleafError("citation_mismatch", "stored location payload does not match citation location")
    return s_kind, s_ver, canon


_DICT_METHOD_HINTS: frozenset[str] = frozenset({"get", "keys", "items", "values", "setdefault", "pop"})


@dataclass(frozen=True, slots=True)
class Citation:
    """An immutable citation pointing to a typed `location` inside a versioned source unit.

    `str(citation)` is the reference a layer stores.
    """

    ref: str
    unit_ref: str
    found_in: str
    location: Location
    quote: str | None = None
    # the text the span is in; a callable reads it (a pulled copy's PDF page) the first time `text` is asked for
    _text: str | Callable[[], str] | None = field(default=None, repr=False, compare=False)
    # where the cited bytes are on disk; read through `path`, which refuses a moved or changed `copy=False` original
    _path: str | None = None
    parent: str | None = None
    label: str | None = None
    meta: Mapping[str, Any] | None = None
    _bucket: weakref.ReferenceType[Bucket] | None = field(default=None, repr=False, compare=False, hash=False)
    # non-owning bucket identity (resolved path, inode) so cross-bucket checks fail closed even after GC
    _bucket_id: tuple[str, int] | None = field(default=None, repr=False, compare=False, hash=False)
    # the page its chain lands on, found when it was read, so it still answers once the bucket is closed
    _page: int | None = field(default=None, repr=False, compare=False, hash=False)
    # the logical file name its chain lands on, found when it was read, so it still answers once the bucket is closed
    _file: str | None = field(default=None, repr=False, compare=False, hash=False)
    # original `(kind, version, canonical_location_json)` preserved when decoded from a different plugin version
    _stored_location: tuple[str, int, str] | None = field(default=None, repr=False, compare=False, hash=False)
    # cached (bucket_token, parent_citations) for chain(), excluded from init so dataclasses.replace resets it
    _chain_cache: tuple[_ChainToken, tuple[Citation, ...]] | None = field(
        default=None, init=False, repr=False, compare=False, hash=False
    )

    def __post_init__(self) -> None:
        if self._bucket is not None:
            b = self._bucket()
            if b is not None:
                object.__setattr__(self, "_bucket_id", getattr(b, "core", b).bucket_id)
        _check_utf8(self.ref, "ref")
        _check_utf8(self.unit_ref, "unit_ref")
        _check_utf8(self.found_in, "found_in")
        if not plugins.is_valid_location(self.location):
            raise LaceleafError("citation_mismatch", f"unsupported citation location {type(self.location).__name__}")
        if isinstance(self.location, TextSpan):
            _check_utf8(self.quote, "quote")
        elif isinstance(self.location, (WholeFile, WholeUnit)):
            if self.quote is not None:
                kind_label = "whole-file" if isinstance(self.location, WholeFile) else "whole-unit"
                raise LaceleafError("citation_mismatch", f"{kind_label} citations do not carry a quote")
        elif self.quote is not None:
            _check_utf8(self.quote, "quote")
        if self.label is not None:
            _check_utf8(self.label, "label")
        if self.meta is not None:
            frozen_meta = freeze_json(self.meta) if isinstance(self.meta, Mapping) else self.meta
            plugins.canonical_json(frozen_meta, "meta")
            object.__setattr__(self, "meta", frozen_meta)

    def __str__(self) -> str:
        return self.ref

    if not TYPE_CHECKING:

        def __getattr__(self, name: str) -> NoReturn:
            if name.startswith("_"):
                raise AttributeError(name)
            if name in _DICT_METHOD_HINTS:
                raise AttributeError(
                    f"'Citation' object has no attribute {name!r}; Citation is an object, not a dict. "
                    "Call cite.to_dict() or use rel.to_records() for JSON-ready dicts.",
                    name=name,
                    obj=self,
                )
            raise AttributeError(f"'Citation' object has no attribute {name!r}", name=name, obj=self)

    def _offline_scope(self) -> AbstractContextManager[None]:
        b = self._bucket() if self._bucket is not None else None
        return offline_mod.offline_scope(bool(getattr(getattr(b, "core", b), "offline", False)) if b is not None else False)

    @property
    def text(self) -> str | None:
        """The text the span is in: the cited field's value, or the PDF page's text."""
        if callable(self._text):
            with self._offline_scope():
                object.__setattr__(self, "_text", self._text())
        return cast(str | None, self._text)

    @property
    def field(self) -> str | None:
        return self.location.field if isinstance(self.location, TextSpan) else None

    @property
    def page(self) -> int | None:
        """The PDF page this citation is on: its own, or the page of the first file citation in `chain()`."""
        own = _own_page(self) or self._page
        if own is not None:
            return own
        surface = self._surface()
        return None if surface is None else (_own_page(surface) or surface._page)

    @property
    def path(self) -> str | None:
        """Where the cited bytes are on disk, or None. Raises `gone` when they were added with `copy=False` and the
        original has since moved or changed, so the path never leads to bytes other than the ones cited."""
        if self._path is not None:
            check_linked(self._path)
        return self._path

    def _own_file(self) -> str | None:
        if self._file is not None:
            return self._file
        return self.found_in if self._path is not None else None

    @property
    def file(self) -> str | None:
        """The logical file name this citation is from: its own, or the file of the first file citation in `chain()`."""
        own = self._own_file()
        if own is not None:
            return own
        for cite in self.chain():
            if (found := cite._own_file()) is not None:
                return found
        return None

    @property
    def start(self) -> int | None:
        return self.location.start if isinstance(self.location, TextSpan) else None

    @property
    def end(self) -> int | None:
        return self.location.end if isinstance(self.location, TextSpan) else None

    @property
    def t0(self) -> float | None:
        return self.location.t0 if isinstance(self.location, TimeRange) else None

    @property
    def t1(self) -> float | None:
        return self.location.t1 if isinstance(self.location, TimeRange) else None

    @property
    def bbox(self) -> tuple[float, float, float, float] | None:
        return self.location.rect if isinstance(self.location, Box) else None

    @property
    def width(self) -> float | None:
        return self.location.width if isinstance(self.location, Box) else None

    @property
    def height(self) -> float | None:
        return self.location.height if isinstance(self.location, Box) else None

    def chain(self) -> tuple[Citation, ...]:
        """Return this citation followed by any readable parent citations from its originating bucket."""
        if self.parent is None or self.parent == self.ref:
            return (self,)
        bucket = self._bucket() if self._bucket is not None else None
        if bucket is None or _is_closed_bucket(bucket):
            return (self,)
        token = _chain_token(bucket)
        cached = self._chain_cache
        if token is not None and cached is not None and cached[0] == token:
            return (self, *cached[1])
        from .. import citations

        with self._offline_scope():
            parents, post_token, complete = citations.read_chain_parents(getattr(bucket, "core", bucket), self)
        if post_token is not None and complete:
            _seed_chain_cache(self, parents, post_token)
        return (self, *parents)

    def show(self, **kwargs: Any) -> Any:
        """Render this citation via the registered display renderer or built-in fallback."""
        bucket = self._bucket() if self._bucket is not None else None
        target = dataclasses.replace(self, _bucket=None) if (bucket is not None and _is_closed_bucket(bucket)) else self
        with self._offline_scope():
            return display.show_citation(target, **kwargs)

    def _repr_html_(self) -> str:
        return display.as_display_view(self.show()).markup

    def highlights(self) -> tuple[Box, ...]:
        """Normalized boxes for this citation on the image `page_image()` returns, or () when it has none.

        A span in a layer row is placed through the bucket it was read from: by the row's OCR `lines` when their
        texts joined with newlines are the cited text, or by the row's parent citation when the cited text is a
        copy of that citation's quote. Each covered OCR line keeps its exact measured box; to cite separate
        non-contiguous evidence without pulling in intervening gutter lines, return a list of citations such as
        `[row.cite(part1, field="text"), row.cite(part2, field="text")]`.
        """
        with self._offline_scope():
            return self._highlights(8)

    def _highlights(self, depth: int) -> tuple[Box, ...]:
        return self._placed(depth)[0]

    def _placed(self, depth: int) -> tuple[tuple[Box, ...], bool]:
        """`highlights()`, and whether they were looked up in a PDF page's text layer (so no boxes means the cited
        text has no place on the rendered page, such as text drawn outside the page's crop box)."""
        loc = self.location
        if isinstance(loc, Box):
            return (loc,), False
        if not isinstance(loc, TextSpan):
            return (), False
        if loc.page is not None:
            if not (self._path and self.quote):
                return (), False
            return _pdf_span_highlights(ensure(self._path), loc.page, self.text, loc.ranges), True
        return self._layer_span_highlights(loc, depth)

    def _layer_span_highlights(self, loc: TextSpan, depth: int) -> tuple[tuple[Box, ...], bool]:
        bucket = self._bucket() if self._bucket is not None else None
        if bucket is None or _is_closed_bucket(bucket) or loc.field is None or self.text is None or self.parent is None or depth <= 0:
            return (), False
        chain = self.chain()
        if len(chain) < 2:
            return (), False
        parent = chain[1]
        from .. import citations

        lines = citations.row_lines(getattr(bucket, "core", bucket), self.unit_ref)
        if lines is not None and "\n".join(text for text, _ in lines) == self.text:
            surface = _surface_from_chain(chain[1:])
            if surface is None:
                return (), False
            return _line_boxes(lines, loc.ranges, surface, _row_words(getattr(bucket, "core", bucket), self.unit_ref)), False
        if parent.quote != self.text:
            return (), False
        target = _shifted_parent_for_highlights(parent, loc, self.quote)
        return ((), False) if target is None else target._placed(depth - 1)

    def page_image(self, dpi: int = 150) -> Path:
        """The PNG of the page this citation is on (or the cited image file), which `highlights()` is normalized to."""
        if self._bucket is None:
            raise LaceleafError("invalid_argument", "page_image() needs a citation read with b.read(ref)")
        bucket = self._bucket()
        if bucket is None or _is_closed_bucket(bucket):
            raise LaceleafError("closed", "bucket is closed")
        core: Any = getattr(bucket, "core", bucket)
        with self._offline_scope():
            surface = self._surface()
            if surface is None or surface._path is None:
                raise LaceleafError("invalid_argument", f"{self.ref!r} is not on a PDF page or an image")
            if surface.page is not None:
                if hasattr(bucket, "render_page"):
                    return bucket.render_page(surface.unit_ref, dpi)
                return render_pdf_page_png(core.root, ensure(surface._path), surface.page, dpi)
            return render_oriented_image_png(core.root, ensure(surface._path), cache=getattr(core, "scratch", None))

    def _surface(self) -> Citation | None:
        """The first citation in `chain()` into a file, when it is on a PDF page or an image; None otherwise."""
        return _surface_from_chain(self.chain())

    def to_dict(self, *, chain: bool = False, highlights: bool = True) -> dict[str, Any]:
        """Plain JSON for showing this citation in a web page. It never raises for a missing source; see `status`.

        Keys:
        - `ref`, `unit_ref`, `found_in`, `parent`, `label`, `quote`: as on the citation.
        - `kind` and `location`: the location's registered kind (`text_span`, `box`, `time_range`, `whole_file`,
          `whole_unit`, or a plugin kind) and its fields. Text offsets count Python characters (code points).
        - `file`, `page`: the logical file name and PDF page the citation lands on, through its chain.
        - `time_range`: `{"t0", "t1"}` in seconds of the first `time_range` location in its chain (its own, or a
          parent's, such as the recording a transcript span sits in), or None.
        - `surface`: `{"unit_ref", "page"}` of the PDF page or image the boxes are drawn on, or None. A page-image
          route maps it to a URL; `page` is None for an image file.
        - `highlights`: normalized `[0, 1]` top-left boxes on that surface (omitted with `highlights=False`).
          To show the page with these boxes in a browser, use <laceleaf-page-viewer> from laceleaf.ui (see AGENTS.md).
        - `status`: `located`; `not_located` when the quote the model gave was not found, so the citation names
          only a page or row (`attempted_quote` holds it), or when the quote is in a PDF page's text layer but none
          of it is drawn on the page (text placed outside the crop box), so there is no box to show (this is
          checked only when `highlights` are computed); `gone` when the cited file was added with `copy=False`
          and has moved or changed.
        - `grounding`: how an extractor placed the quote (`text_match`, `ocr_match`, `model_bbox`, `form_box`,
          `page`, `unit`), from `meta`, or None.
        - `meta`: the citation's metadata, or None.
        - `chain` (with `chain=True`): the parent citations, nearest first, each without its own `chain`.
        """
        status = "located"
        try:
            self.path  # noqa: B018 - raises `gone` for a moved or changed copy=False original
            surface = self._surface()
            if surface is not None and surface is not self:
                surface.path  # noqa: B018
        except LaceleafError as exc:
            if exc.code != "gone":
                raise
            status, surface = "gone", None
        meta_dict: dict[str, Any] | None = None if self.meta is None else _json_copy(self.meta, "meta")
        attempted = meta_dict.get("attempted_quote") if isinstance(meta_dict, dict) else None
        grounding = meta_dict.get("grounding") if isinstance(meta_dict, dict) else None
        # an extractor keeps `attempted_quote` beside a found quote too (when the value failed validation); the
        # quote was not found only when the citation itself carries no quote
        if status == "located" and attempted is not None and self.quote is None:
            status = "not_located"
        kind, location = _location_json(self.location)
        timed = next((c.location for c in self.chain() if isinstance(c.location, TimeRange)), None)
        out: dict[str, Any] = {
            "ref": self.ref,
            "unit_ref": self.unit_ref,
            "found_in": self.found_in,
            "kind": kind,
            "location": location,
            "quote": self.quote,
            "attempted_quote": attempted,
            "grounding": grounding,
            "label": self.label,
            "status": status,
            "file": self.file,
            "page": self.page,
            "time_range": None if timed is None else {"t0": timed.t0, "t1": timed.t1},
            "surface": None if surface is None or surface._path is None else {"unit_ref": surface.unit_ref, "page": surface.page},
            "parent": self.parent,
            "meta": meta_dict,
        }
        if highlights:
            boxes: tuple[Box, ...] = ()
            if status == "located":
                try:
                    with self._offline_scope():
                        boxes, on_text_layer = self._placed(8)
                except LaceleafError as exc:
                    # a pulled bucket whose remote copy cannot be fetched right now: no boxes, nothing raised
                    if exc.code not in ("unreachable", "offline", "gone"):
                        raise
                else:
                    if on_text_layer and not boxes:
                        out["status"] = "not_located"
            out["highlights"] = [{"x0": b.x0, "y0": b.y0, "x1": b.x1, "y1": b.y1} for b in boxes]
        if chain:
            out["chain"] = [p.to_dict(highlights=highlights) for p in self.chain()[1:]]
        return out

    def _serialized_location(self) -> tuple[str, int, str]:
        if self._stored_location is not None:
            return _validate_stored_location(self.location, self._stored_location)
        return plugins.serialize_location(self.location)

    def _expected_ref(self) -> str:
        if self._stored_location is not None:
            kind, version, loc_json = self._serialized_location()
            return _location_ref_from_parts(
                self.unit_ref, kind, version, loc_json, quote=self.quote, label=self.label, meta=self.meta
            )
        return citation_ref(self.unit_ref, self.location, quote=self.quote, label=self.label, meta=self.meta)

    def record(self) -> tuple[Any, ...]:
        """Serialize into a 9-column row for the CITATIONS Parquet table."""
        kind, version, location_json = self._serialized_location()
        meta_json = plugins.canonical_json(self.meta, "meta") if self.meta is not None else None
        return (
            self.ref,
            self.unit_ref,
            self.found_in,
            kind,
            version,
            location_json,
            self.quote,
            self.label,
            meta_json,
        )


def span_highlights(cite: Citation, ranges: Sequence[tuple[int, int]]) -> list[tuple[Box, ...]]:
    """`highlights()` of each `(start, end)` range of the text `cite` spans, as if each were cited on its own.

    `cite` is a text-span citation whose `text` the ranges index; its chain is read once and shared."""
    loc = cite.location
    if not isinstance(loc, TextSpan) or cite.text is None:
        return [() for _ in ranges]
    text = cite.text
    cite.chain()
    out: list[tuple[Box, ...]] = []
    with cite._offline_scope():
        for start, end in ranges:
            one = dataclasses.replace(
                cite, location=TextSpan(start, end, field=loc.field, page=loc.page), quote=text[start:end]
            )
            object.__setattr__(one, "_chain_cache", cite._chain_cache)
            out.append(one._highlights(8))
    return out


def _row_words(core: Any, unit_ref: str) -> tuple[tuple[str, tuple[float, float, float, float]], ...]:
    """The row's OCR `words` column as `(text, normalized box)` pairs in line order, or () if absent or invalid."""
    from ..citations.read import _lookup_unit, _unit_lookup_targets

    with core._read_rev() as rev, core._read_cursor(rev, targets=_unit_lookup_targets(rev, unit_ref)) as con:
        found = _lookup_unit(con, rev, unit_ref, columns=("unit_ref", "words"))
    raw = found[1].get("words") if found is not None else None
    return _parse_words(raw)


def _parse_words(raw: Any) -> tuple[tuple[str, tuple[float, float, float, float]], ...]:
    """`[{"text", "x0", "y0", "x1", "y1"}, ...]` as `(text, box)` pairs, or () when any item is not a valid word box."""
    if not isinstance(raw, list):
        return ()
    out: list[tuple[str, tuple[float, float, float, float]]] = []
    for item in raw:
        if not isinstance(item, Mapping) or not isinstance(item.get("text"), str):
            return ()
        x0, y0, x1, y1 = (item.get(k) for k in ("x0", "y0", "x1", "y1"))
        if not all(isinstance(v, float) for v in (x0, y0, x1, y1)) or not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):  # type: ignore[operator]
            return ()
        out.append((item["text"], (x0, y0, x1, y1)))  # type: ignore[arg-type]
    return tuple(out)


def _shifted_parent_for_highlights(parent: Citation, loc: TextSpan, quote: str | None) -> Citation | None:
    if not isinstance(parent.location, TextSpan):
        return parent
    shifted = _shift_into(parent.location, loc)
    if shifted is None:
        return None
    shifted_parent = dataclasses.replace(parent, location=shifted, quote=quote)
    if parent._chain_cache is not None:
        object.__setattr__(shifted_parent, "_chain_cache", parent._chain_cache)
    return shifted_parent


def _locate_explicit_span(text: str, quote: str | None, start: int | None, end: int | None) -> tuple[int, int]:
    if start is None or end is None or not 0 <= start < end <= len(text):
        raise LaceleafError(
            "citation_mismatch",
            f"span [{start}, {end}) is empty or not inside the text (length {len(text)})",
        )
    if quote is not None and text[start:end] != quote:
        raise LaceleafError("citation_mismatch", f"the text at [{start}, {end}) is not {quote!r}")
    return start, end


def _locate_quote_at(text: str, quote: str, at: int) -> tuple[int, int]:
    if at >= 0 and text[at : at + len(quote)] == quote:
        return at, at + len(quote)
    if at >= 0 and quote.strip():
        for join_line in (False, True):
            for span_start, span_end in find_normalized_spans(
                text,
                quote,
                join_line_hyphens=join_line,
                case_sensitive=True,
            ):
                if span_start == at:
                    return span_start, span_end
    raise LaceleafError("citation_mismatch", f"the text at {at} is not {quote!r}")


def locate(
    text: object,
    quote: str | None,
    at: int | None,
    start: int | None,
    end: int | None,
) -> tuple[int, int]:
    """Check a cite() request against `text` and return the span it names."""
    if not isinstance(text, str):
        raise LaceleafError("citation_mismatch", "there is no text here to cite")
    if any(v is not None and type(v) is not int for v in (at, start, end)):
        raise LaceleafError("citation_mismatch", "at=, start= and end= are whole-number offsets into the text")
    if quote is not None and (not isinstance(quote, str) or not quote):
        raise LaceleafError("citation_mismatch", "a quote is text and is not empty")
    if start is not None or end is not None:
        return _locate_explicit_span(text, quote, start, end)
    if quote is None:
        if at is not None:
            raise LaceleafError("citation_mismatch", "at= needs a quote")
        return 0, len(text)
    if at is not None:
        return _locate_quote_at(text, quote, at)
    spans = find_quote_spans(text, quote, case_sensitive=True)
    if not spans:
        raise LaceleafError("citation_mismatch", f"{quote!r} does not occur in the text")
    if len(spans) > 1:
        raise LaceleafError("citation_ambiguous", f"{quote!r} occurs more than once; say which with at=")
    return spans[0]


def _parse_span_piece(piece: object, text_len: int, prev: tuple[int, int] | None) -> tuple[int, int]:
    if isinstance(piece, (str, bytes)) or not isinstance(piece, Sequence) or len(piece) != 2:
        raise LaceleafError("citation_mismatch", f"spans= takes a list of (start, end) pairs, not {piece!r}")
    start, end = piece
    if type(start) is not int or type(end) is not int:
        raise LaceleafError("citation_mismatch", f"spans= pieces are whole-number offsets into the text, not {piece!r}")
    if start >= end:
        raise LaceleafError("citation_mismatch", f"spans= piece [{start}, {end}) is empty")
    if start < 0 or end > text_len:
        raise LaceleafError(
            "citation_mismatch", f"spans= piece [{start}, {end}) is not inside the text (length {text_len})"
        )
    if prev is not None:
        prev_start, prev_end = prev
        if start < prev_start:
            raise LaceleafError(
                "citation_mismatch",
                f"spans= pieces must be in text order: [{start}, {end}) comes before [{prev_start}, {prev_end})",
            )
        if start < prev_end:
            raise LaceleafError("citation_mismatch", f"spans= pieces [{prev_start}, {prev_end}) and [{start}, {end}) overlap")
        if start == prev_end:
            raise LaceleafError(
                "citation_mismatch",
                f"spans= pieces [{prev_start}, {prev_end}) and [{start}, {end}) touch; cite them as one range",
            )
    return start, end


def locate_pieces(text: object, quote: str | None, spans: object) -> TextSpan:
    """Check a cite(spans=...) request against `text` and return the span it names; one piece is a plain range."""
    if not isinstance(text, str):
        raise LaceleafError("citation_mismatch", "there is no text here to cite")
    if isinstance(spans, (str, bytes)) or not isinstance(spans, Sequence):
        raise LaceleafError("citation_mismatch", "spans= takes a list of (start, end) pairs")
    if not spans:
        raise LaceleafError("citation_mismatch", "spans= needs at least one (start, end) pair")
    pieces: list[tuple[int, int]] = []
    text_len = len(text)
    for piece in spans:
        pieces.append(_parse_span_piece(piece, text_len, pieces[-1] if pieces else None))
    span = TextSpan(pieces[0][0], pieces[-1][1], spans=tuple(pieces) if len(pieces) > 1 else None)
    if quote is not None and span.quote_of(text) != quote:
        raise LaceleafError("citation_mismatch", f"the text at spans {pieces} is not {quote!r}")
    return span


def _freeze_meta(meta: Mapping[str, Any] | None) -> Mapping[str, Any] | None:
    if meta is None:
        return None
    return cast(Mapping[str, Any], freeze_json(meta)) if isinstance(meta, Mapping) else meta


def _clean_extras(
    quote: str | None,
    label: str | None,
    meta: Mapping[str, Any] | None,
) -> tuple[str | None, str | None, Mapping[str, Any] | None]:
    clean_quote = _check_utf8(quote, "a quote") if quote is not None else None
    clean_label = _check_utf8(label, "label") if label is not None else None
    return clean_quote, clean_label, _freeze_meta(meta)


def _extra_ref_tag(label: str | None, meta: Mapping[str, Any] | None) -> str:
    if label is None and meta is None:
        return ""
    frozen = _freeze_meta(meta)
    meta_json = plugins.canonical_json(frozen, "meta") if frozen is not None else None
    return f"~{digest(label, meta_json, size=4)}"


def _location_ref_from_parts(
    unit_ref: str,
    kind: str,
    version: int,
    loc_json: str,
    quote: str | None = None,
    label: str | None = None,
    meta: Mapping[str, Any] | None = None,
) -> str:
    frozen = _freeze_meta(meta)
    meta_json = plugins.canonical_json(frozen, "meta") if frozen is not None else None
    tag = digest(unit_ref, kind, version, loc_json, quote, label, meta_json, size=6)
    return f"{unit_ref}#k:{kind}:{tag}"


def _location_ref(
    unit_ref: str, location: Any, quote: str | None = None, label: str | None = None, meta: Mapping[str, Any] | None = None,
) -> str:
    kind, version, loc_json = plugins.serialize_location(location)
    return _location_ref_from_parts(unit_ref, kind, version, loc_json, quote, label, meta)


def citation_ref(
    unit_ref: str, loc: Location, *, quote: str | None = None, label: str | None = None, meta: Mapping[str, Any] | None = None,
) -> str:
    """Canonical citation ref for any built-in or registered plugin location."""
    frozen = _freeze_meta(meta)
    if isinstance(loc, TextSpan):
        prefix = f"{loc.field}:" if loc.field is not None else ""
        return f"{unit_ref}#{prefix}{','.join(f'{s}-{e}' for s, e in loc.ranges)}{_extra_ref_tag(label, frozen)}"
    if isinstance(loc, Box):
        parts: list[Any] = [unit_ref, list(loc.rect), quote]
        if label is not None or frozen is not None:
            parts.extend([label, plugins.canonical_json(frozen, "meta") if frozen is not None else None])
        return f"{unit_ref}#b:{loc.x0!r},{loc.y0!r},{loc.x1!r},{loc.y1!r}:{digest(*parts, size=6)}"
    if isinstance(loc, TimeRange):
        parts = [loc.t0, loc.t1, quote]
        if label is not None or frozen is not None:
            parts.extend([label, plugins.canonical_json(frozen, "meta") if frozen is not None else None])
        return f"{unit_ref}#t:{loc.t0!r}-{loc.t1!r}:{digest(*parts, size=6)}"
    if isinstance(loc, WholeFile):
        return f"{unit_ref}#file{_extra_ref_tag(label, frozen)}"
    if isinstance(loc, WholeUnit):
        return f"unit:{unit_ref}" if label is None and frozen is None else f"{unit_ref}#unit{_extra_ref_tag(label, frozen)}"
    if plugins.is_valid_location(loc):
        return _location_ref(unit_ref, loc, quote, label, frozen)
    raise LaceleafError("citation_mismatch", f"unsupported location {type(loc).__name__}")


def _span_cite(
    unit_ref: str, source: str, text: str, quote: str | None, *, field: str | None = None,
    page: int | None = None, path: str | None = None, at: int | None = None,
    start: int | None = None, end: int | None = None, spans: object = None,
    label: str | None = None, meta: Mapping[str, Any] | None = None, parent: str | None = None,
) -> Citation:
    if spans is None:
        span_start, span_end = locate(text, quote, at, start, end)
        located = TextSpan(span_start, span_end)
    elif any(v is not None for v in (at, start, end)):
        raise LaceleafError("citation_mismatch", "spans= cannot be combined with at=, start= or end=")
    else:
        located = locate_pieces(text, quote, spans)
    loc = TextSpan(located.start, located.end, field=field, page=page, spans=located.spans)
    frozen_meta = _freeze_meta(meta)
    ref = citation_ref(unit_ref, loc, label=label, meta=frozen_meta)
    return Citation(
        ref, unit_ref, source, loc, quote=loc.quote_of(text), _text=text, _path=path, parent=parent, label=label, meta=frozen_meta,
    )


def _whole_file_cite(
    unit_ref: str, source: str, path: str, *, label: str | None = None, meta: Mapping[str, Any] | None = None,
) -> Citation:
    frozen_meta = _freeze_meta(meta)
    loc = WholeFile()
    return Citation(citation_ref(unit_ref, loc, label=label, meta=frozen_meta), unit_ref, source, loc, _path=path, label=label, meta=frozen_meta)


def _location_cite(
    unit_ref: str, source: str, location: Any, *, quote: str | None = None,
    path: str | None = None, label: str | None = None, meta: Mapping[str, Any] | None = None, parent: str | None = None,
    page: int | None = None,
) -> Citation:
    clean_quote, clean_label, meta_dict = _clean_extras(quote, label, meta)
    ref = citation_ref(unit_ref, location, quote=clean_quote, label=clean_label, meta=meta_dict)
    return Citation(
        ref, unit_ref, source, location, quote=clean_quote, _path=path, parent=parent, label=clean_label, meta=meta_dict,
        _page=page,
    )


def _bbox_cite(
    unit_ref: str, source: str, page: int | None, path: str, size: tuple[float | None, float | None],
    quote: str | None, bbox: Sequence[object], extras: tuple[object, ...],
    *, label: str | None = None, meta: Mapping[str, Any] | None = None,
) -> Citation:
    if any(v is not None for v in extras):
        raise LaceleafError("citation_mismatch", "bbox citations cannot be combined with text-span or time-range arguments")
    if not isinstance(bbox, (tuple, list)) or len(bbox) != 4:
        raise LaceleafError("citation_mismatch", "bbox must be a 4-element tuple or list (x0, y0, x1, y1)")
    msg = "bbox coordinates must be finite real numbers in [0, 1]"
    x0, y0, x1, y1 = (_parse_finite_float(v, msg) for v in bbox)
    box = Box(x0, y0, x1, y1, page=page, width=size[0], height=size[1])
    clean_quote, clean_label, meta_dict = _clean_extras(quote, label, meta)
    ref = citation_ref(unit_ref, box, quote=clean_quote, label=clean_label, meta=meta_dict)
    return Citation(ref, unit_ref, source, box, quote=clean_quote, _path=path, label=clean_label, meta=meta_dict)


def _time_cite(
    file_ref: str, source: str, file_duration: float, window: tuple[float, float],
    quote: str | None, bounds: tuple[object, object], extras: tuple[object, ...],
    *, path: str | None = None, label: str | None = None, meta: Mapping[str, Any] | None = None,
) -> Citation:
    if any(v is not None for v in extras):
        raise LaceleafError("citation_mismatch", "time-range citations take only quote, t0= and t1=")
    win_t0, win_t1 = window
    raw_t0, raw_t1 = bounds
    if raw_t0 is None and raw_t1 is None:
        t0, t1 = float(win_t0), float(win_t1)
    elif raw_t0 is None or raw_t1 is None:
        raise LaceleafError("citation_mismatch", "both t0= and t1= are required for a time-range citation")
    else:
        msg = "t0= and t1= must be finite numbers in seconds"
        t0 = _parse_finite_float(raw_t0, msg)
        t1 = _parse_finite_float(raw_t1, msg)
    if not (0.0 <= t0 < t1 <= max(file_duration, win_t1) and win_t0 <= t0 and t1 <= win_t1):
        raise LaceleafError(
            "citation_mismatch",
            f"time range [{t0}, {t1}) is empty or outside [{win_t0}, {win_t1}] (file duration {file_duration})",
        )
    clean_quote, clean_label, meta_dict = _clean_extras(quote, label, meta)
    loc = TimeRange(t0, t1)
    ref = citation_ref(file_ref, loc, quote=clean_quote, label=clean_label, meta=meta_dict)
    return Citation(ref, file_ref, source, loc, quote=clean_quote, _path=path, label=clean_label, meta=meta_dict)
