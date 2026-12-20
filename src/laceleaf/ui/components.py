"""Python documentation objects for Laceleaf's bundled browser web components.

Each exported object mirrors one custom element shipped under
``laceleaf/ui/assets/laceleaf-*.js`` and loads its docstring directly from that JS
file's leading JSDoc comment so ``help(laceleaf.ui.PageViewer)`` stays in sync
with the assets while ``help(laceleaf.ui)`` remains concise.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, ClassVar, NoReturn, Self

_ASSETS_DIR = Path(__file__).resolve().parent / "assets"
_JSDOC_BLOCK_RE = re.compile(r"^/\*\*(.*?)\*/", re.DOTALL)
_JSDOC_STAR_RE = re.compile(r"^[ \t]*\* ?")
_LINE_COMMENT_RE = re.compile(r"^[ \t]*// ?")


def _read_jsdoc(asset_path: Path) -> str:
    """Extract and clean the leading JSDoc (or ``//``) comment block from a JS asset."""
    try:
        text = asset_path.read_text(encoding="utf-8").lstrip()
    except (OSError, UnicodeDecodeError):
        return ""

    block = _JSDOC_BLOCK_RE.match(text)
    if block is not None:
        lines = [_JSDOC_STAR_RE.sub("", line).rstrip() for line in block.group(1).splitlines()]
        return "\n".join(lines).strip()

    if text.startswith("//"):
        comment_lines: list[str] = []
        for raw_line in text.splitlines():
            if not raw_line.lstrip().startswith("//"):
                break
            comment_lines.append(_LINE_COMMENT_RE.sub("", raw_line).rstrip())
        return "\n".join(comment_lines).strip()

    return ""


class WebComponent:
    """Base class for Laceleaf browser web component documentation objects.

    Each exported component is a singleton instance that cannot be called in
    Python; include ``/laceleaf/ui/index.js`` and use its custom element tag in
    HTML, or pass it to ``help(...)`` to view its properties and events.
    """

    __slots__ = ()

    tag: ClassVar[str]
    asset: ClassVar[str]

    def __new__(cls, *args: Any, **kwargs: Any) -> Self:
        """Browser web component; cannot be instantiated directly in Python."""
        if cls is WebComponent:
            raise TypeError(
                "WebComponent is a browser web component base class, not a Python object."
            )
        return super().__new__(cls)

    def __call__(self, *args: Any, **kwargs: Any) -> NoReturn:
        """Browser web component; cannot be called in Python."""
        cls = type(self)
        raise TypeError(
            f"<{cls.tag}> is a browser web component, not a Python object. "
            f"Include /laceleaf/ui/index.js and use <{cls.tag}></{cls.tag}> in HTML; "
            f"see help(laceleaf.ui.{cls.__name__})."
        )

    def __repr__(self) -> str:
        """Compact summary shown in ``help(laceleaf.ui)``."""
        return f"<{self.tag}> help(ui.{type(self).__name__})"


def _make_component(name: str, tag: str, asset: str) -> WebComponent:
    cls: type[WebComponent] = type(
        name,
        (WebComponent,),
        {
            "__slots__": (),
            "__module__": __name__,
            "__doc__": _read_jsdoc(_ASSETS_DIR / asset),
            "tag": tag,
            "asset": asset,
        },
    )
    return cls()


PageViewer: WebComponent = _make_component(
    "PageViewer", "laceleaf-page-viewer", "laceleaf-page-viewer.js"
)
Player: WebComponent = _make_component(
    "Player", "laceleaf-player", "laceleaf-player.js"
)
Transcript: WebComponent = _make_component(
    "Transcript", "laceleaf-transcript", "laceleaf-transcript.js"
)
TextView: WebComponent = _make_component(
    "TextView", "laceleaf-text-view", "laceleaf-text-view.js"
)
Gallery: WebComponent = _make_component(
    "Gallery", "laceleaf-gallery", "laceleaf-gallery.js"
)
Table: WebComponent = _make_component("Table", "laceleaf-table", "laceleaf-table.js")
Filter: WebComponent = _make_component("Filter", "laceleaf-filter", "laceleaf-filter.js")
Entry: WebComponent = _make_component("Entry", "laceleaf-entry", "laceleaf-entry.js")
Citation: WebComponent = _make_component("Citation", "laceleaf-citation", "laceleaf-citation.js")
Inspector: WebComponent = _make_component("Inspector", "laceleaf-inspector", "laceleaf-inspector.js")
Map: WebComponent = _make_component("Map", "laceleaf-map", "laceleaf-map.js")

_COMPONENTS: tuple[WebComponent, ...] = (
    PageViewer,
    Player,
    Transcript,
    TextView,
    Gallery,
    Table,
    Filter,
    Entry,
    Citation,
    Inspector,
    Map,
)

__all__ = [
    "PageViewer",
    "Player",
    "WebComponent",
    "Transcript",
    "TextView",
    "Gallery",
    "Table",
    "Filter",
    "Entry",
    "Citation",
    "Inspector",
    "Map",
]
