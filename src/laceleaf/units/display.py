"""Display registry and minimal plain-text fallbacks for `.show()` on citations, relations, and run results."""
from __future__ import annotations

import html
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from ..errors import LaceleafError
from ..storage.handles import _is_evidence_relation, _relation_bucket
from . import plugins

if TYPE_CHECKING:
    from ..pipeline.run import Preview
    from ..relation import Relation
    from . import Citation

DEFAULT_SHOW_LIMIT: int = 50

type DisplayKey = str | type[Any]
type DisplayKeySpec = DisplayKey | Sequence[DisplayKey]
type DisplayRenderer = Callable[..., Any]

_RENDERERS: dict[DisplayKey, DisplayRenderer] = {}


@dataclass(frozen=True, slots=True)
class DisplayView:
    """Minimal displayable object returned by built-in `.show()` fallbacks and `laceleaf.render()`."""

    text: str
    markup: str

    @property
    def html(self) -> str:
        return self.markup

    def __str__(self) -> str:
        return self.text

    __repr__ = __str__   # a REPL echoes the text table; notebooks use _repr_html_

    def _repr_html_(self) -> str:
        return self.markup

    def to_bundle(self) -> dict[str, str]:
        return {"text/html": self.markup, "text/plain": self.text}

    def save(self, path: str | Path, *, standalone: bool = True) -> Path:
        """Write rendered HTML to `path`, optionally wrapped in a minimal standalone UTF-8 HTML document."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        body = self.markup
        if standalone and not body.lstrip().lower().startswith(("<!doctype", "<html")):
            body = (
                "<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
                "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\"></head>"
                f"<body>{body}</body></html>\n"
            )
        out.write_text(body, encoding="utf-8")
        return out


class CitationList(list["Citation"]):
    """Plain list of Citation objects with `.show()`, `.render()`, and notebook `_repr_html_()` helpers."""

    def show(self, **kwargs: Any) -> Any:
        return show_citations(self, **kwargs)

    def render(self, *, format: Literal["html", "text", "bundle"] = "html", **kwargs: Any) -> str | dict[str, str]:
        return render(self, format=format, **kwargs)

    def _repr_html_(self) -> str:
        return as_display_view(self.show()).markup


def _normalize_keys(key: DisplayKeySpec) -> tuple[DisplayKey, ...]:
    raw_keys: tuple[Any, ...] = (
        tuple(key) if isinstance(key, Sequence) and not isinstance(key, (str, bytes, bytearray)) else (key,)
    )
    if not raw_keys:
        raise LaceleafError("invalid_argument", "display key cannot be empty")
    for item in raw_keys:
        if not (isinstance(item, type) or (isinstance(item, str) and bool(item.strip()))):
            raise LaceleafError("invalid_argument", f"display key must be a non-empty string or class, not {item!r}")
    return raw_keys


def register_display(key: DisplayKeySpec, renderer: DisplayRenderer) -> None:
    """Register a `.show()` renderer for `'citation'`, `'citations'`, `'relation'`, `'run_result'`, or location class(es)/kind(s)."""
    keys = _normalize_keys(key)
    if not callable(renderer):
        raise LaceleafError("invalid_argument", "display renderer must be callable")
    for item in keys:
        _RENDERERS[item] = renderer


def unregister_display(key: DisplayKeySpec) -> None:
    """Remove a previously registered `.show()` renderer, if present."""
    for item in _normalize_keys(key):
        _RENDERERS.pop(item, None)


def _check_limit(limit: int) -> int:
    if type(limit) is not int or limit < 0:
        raise LaceleafError("invalid_argument", "limit must be a non-negative whole number")
    return limit


def _check_dpi(dpi: Any) -> int:
    if type(dpi) is not int or dpi <= 0:
        raise LaceleafError("invalid_argument", "dpi must be a positive whole number")
    return dpi


def _visual_module() -> Any | None:
    try:
        import laceleaf_tools.display as visual
    except ImportError:
        return None
    return visual


def _plain_table(columns: list[str], rows: list[tuple[Any, ...]], caption: str | None = None) -> DisplayView:
    header = " | ".join(columns)
    body_lines = [" | ".join("" if v is None else str(v) for v in row) for row in rows]
    lines = ([caption] if caption else []) + ([header, "-" * len(header)] if columns else []) + body_lines
    text = "\n".join(lines)
    return DisplayView(text, f"<pre>{html.escape(text)}</pre>")


def _plain_citation(citation: Citation) -> DisplayView:
    lines: list[str] = []
    for item in citation.chain():
        loc_desc = repr(item.location)
        head = f"{item.found_in} [{item.label}]" if item.label else item.found_in
        meta_txt = f" meta={item.meta}" if item.meta is not None else ""
        lines.append(
            f"{head} ({loc_desc}){meta_txt}: {item.quote}" if item.quote is not None else f"{head} ({loc_desc}){meta_txt}"
        )
    text = "\n".join(lines)
    return DisplayView(text, f"<pre>{html.escape(text)}</pre>")


def as_display_view(rendered: Any) -> DisplayView:
    if isinstance(rendered, DisplayView):
        return rendered
    repr_html = getattr(rendered, "_repr_html_", None)
    markup = str(repr_html()) if callable(repr_html) else f"<pre>{html.escape(str(rendered))}</pre>"
    return DisplayView(str(rendered), markup)


def _custom_single_renderer(citation: Citation) -> DisplayRenderer | None:
    loc = citation.location
    kind = plugins.location_kind_of(loc)
    renderer = _RENDERERS.get(type(loc)) or _RENDERERS.get(kind)
    if renderer is not None:
        return renderer
    loc_show = getattr(loc, "show", None)
    if callable(loc_show):
        return lambda c, **kw: loc_show(c, **kw)
    loc_html = getattr(loc, "_repr_html_", None)
    if callable(loc_html):
        return lambda _c, **_kw: DisplayView(str(loc), str(loc_html()))
    return _RENDERERS.get("citation")


def show_citation(citation: Citation, **kwargs: Any) -> Any:
    """Dispatch `citation.show()` to the registered location/citation renderer or built-in fallback."""
    renderer = _custom_single_renderer(citation)
    if renderer is not None:
        return renderer(citation, **kwargs)
    visual = _visual_module()
    if visual is not None:
        return visual.render_citation(citation, **kwargs)
    if "dpi" in kwargs:
        _check_dpi(kwargs["dpi"])
    return _plain_citation(citation)


def show_citations(citations: Sequence[Citation], **kwargs: Any) -> Any:
    """Render one or more citations together via a registered `'citations'` renderer or built-in fallback."""
    items = list(citations)
    batch_renderer = _RENDERERS.get("citations")
    if not items:
        if batch_renderer is None and "dpi" in kwargs:
            _check_dpi(kwargs["dpi"])
        visual = _visual_module()
        if visual is not None:
            return visual.render_citations([], **kwargs)
        return DisplayView("(no citations)", "<pre>(no citations)</pre>")
    if batch_renderer is not None:
        return batch_renderer(items, **kwargs)
    visual = _visual_module()
    if visual is not None:
        return visual.render_citations(items, render_custom=_custom_single_renderer, **kwargs)
    parts: list[Any] = []
    for cite in items:
        custom = _custom_single_renderer(cite)
        if custom is not None:
            parts.append(custom(cite, **kwargs))
        else:
            if "dpi" in kwargs:
                _check_dpi(kwargs["dpi"])
            parts.append(_plain_citation(cite))
    if len(parts) == 1:
        return parts[0]
    views = [as_display_view(part) for part in parts]
    return DisplayView("\n\n".join(v.text for v in views), "".join(v.markup for v in views))


def show(*items: Any, **kwargs: Any) -> Any:
    """Render a citation, multiple citations together, a Relation, or a Preview via registered display renderers."""
    from . import Citation

    if not items:
        raise LaceleafError("invalid_argument", "show() requires at least one citation, relation, or run result")
    if len(items) == 1:
        target = items[0]
        if isinstance(target, Citation):
            return show_citation(target, **kwargs)
        if isinstance(target, Sequence) and not isinstance(target, (str, bytes, bytearray)):
            cites = list(target)
            if not all(isinstance(c, Citation) for c in cites):
                raise LaceleafError("invalid_argument", "show() sequence items must all be Citation objects")
            return show_citations(cites, **kwargs)
        target_show = getattr(target, "show", None)
        if callable(target_show):
            return target_show(**kwargs)
        raise LaceleafError("invalid_argument", f"cannot show object of type {type(target).__name__}")
    cites_list: list[Citation] = []
    for item in items:
        if isinstance(item, Citation):
            cites_list.append(item)
        elif isinstance(item, Sequence) and not isinstance(item, (str, bytes, bytearray)):
            for sub in item:
                if not isinstance(sub, Citation):
                    raise LaceleafError("invalid_argument", "show() multiple arguments must be Citation objects")
                cites_list.append(sub)
        else:
            raise LaceleafError("invalid_argument", "show() multiple arguments must be Citation objects")
    return show_citations(cites_list, **kwargs)


def render(
    *items: Any,
    format: Literal["html", "text", "bundle"] = "html",
    **kwargs: Any,
) -> str | dict[str, str]:
    """Render citations, a Relation or a Preview as HTML or text. For a PDF page PNG: b.render_page(unit_ref, page=n).

    Runs the same display registry as `.show()`; `format="bundle"` returns both.
    """
    if format not in ("html", "text", "bundle"):
        raise LaceleafError("invalid_argument", f"format must be 'html', 'text', or 'bundle', not {format!r}")
    view = as_display_view(show(*items, **kwargs))
    if format == "html":
        return view.markup
    if format == "text":
        return view.text
    return view.to_bundle()


def show_relation(relation: Relation, *, limit: int = DEFAULT_SHOW_LIMIT, as_table: bool = False, **kwargs: Any) -> Any:
    """Dispatch `relation.show()` to grouped citation rendering (for `.evidence`), `'relation'` renderer, or fallback."""
    bound = _check_limit(limit)
    bucket = _relation_bucket(relation)
    if _is_evidence_relation(relation) and not as_table and bucket is not None:
        cites = [] if bound == 0 else relation.citations(limit=bound)
        return show_citations(cites, **kwargs)
    renderer = _RENDERERS.get("relation")
    if renderer is not None:
        return renderer(relation, bucket=bucket, limit=bound, **kwargs)
    columns = list(relation.columns)
    rows = [] if bound == 0 else list(relation.limit(bound).fetchall())
    visual = _visual_module()
    if visual is not None:
        return visual.render_table(columns, rows)
    return _plain_table(columns, rows)


def show_run_result(
    result: Preview,
    *,
    limit: int = DEFAULT_SHOW_LIMIT,
    **kwargs: Any,
) -> Any:
    """Dispatch `result.show()` to the registered `'run_result'` renderer or built-in fallback."""
    bound = _check_limit(limit)
    renderer = _RENDERERS.get("run_result")
    if renderer is not None:
        return renderer(result, limit=bound, **kwargs)
    raw_columns = list(result.rows[0].keys()) if result.rows else [name for name, _ in result.columns]
    columns = [c for c in raw_columns if c != "input_unit_ref"] or raw_columns
    rows = [tuple(row.get(col) for col in columns) for row in result.rows[:bound]]
    visual = _visual_module()
    if visual is not None:
        return visual.render_table(columns, rows, caption=str(result))
    return _plain_table(columns, rows, caption=str(result))
