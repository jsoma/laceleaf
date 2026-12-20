"""Selectolax (Lexbor HTML5) HTML text, passage, link, and inline-mark extraction tools for Laceleaf.

Install the selectolax HTML parser with `python -m pip install 'laceleaf[html]'`.
"""
from __future__ import annotations

import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

import laceleaf
from laceleaf.errors import import_optional
from laceleaf.media.textenc import codec_for_label, decode_text

__all__ = [
    "HtmlBlock", "HtmlDocument", "HtmlLink", "HtmlMark",
    "decode_html_bytes", "html_links", "html_marks", "html_passages", "html_text", "parse_html", "resolve_href",
]

DEFAULT_MARK_TAGS: tuple[str, ...] = ("s", "strike", "del", "u", "ins")
_INSTALL_HTML_HINT = (
    "HTML tools require selectolax. Install it with python -m pip install 'laceleaf[html]'."
)
_HTML_SUFFIXES = frozenset({".html", ".htm"})
_ALWAYS_SKIP_TAGS = frozenset({"head", "script", "style", "noscript", "template", "title"})
_CHROME_TAGS = frozenset({"nav", "header", "footer", "aside"})
_BLOCK_TAGS = frozenset({
    "address", "article", "aside", "blockquote", "caption", "center", "dd", "details", "dialog", "div", "dl", "dt",
    "fieldset", "figcaption", "figure", "footer", "form", "h1", "h2", "h3", "h4", "h5", "h6", "header", "hr",
    "legend", "li", "main", "nav", "p", "pre", "section", "summary", "table", "tr",
})
_CELL_TAGS = frozenset({"td", "th"})
_C0_NON_WS_BYTES = bytes(b for b in range(0x20) if b not in (0x09, 0x0A, 0x0C, 0x0D))
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_META_TAG_RE = re.compile(r"<meta\b[^>]*>", re.IGNORECASE | re.DOTALL)
_CHARSET_RE = re.compile(r"\bcharset\s*=\s*['\"]?\s*([A-Za-z0-9._-]+)", re.IGNORECASE)
_WS_TOKEN_RE = re.compile(r"\s+|\S+")


@dataclass(frozen=True, slots=True)
class HtmlBlock:
    """One non-empty visible text block/passage with visible-text character bounds."""

    index: int
    tag: str
    text: str
    v_start: int
    v_end: int


@dataclass(frozen=True, slots=True)
class HtmlLink:
    """One `<a href=...>` element with raw/resolved href and visible anchor text."""

    raw_href: str
    resolved_href: str
    text: str


@dataclass(frozen=True, slots=True)
class HtmlMark:
    """One logical inline mark (e.g. `<s>`, `<u>`, `<del>`, `<ins>`) with visible-text bounds."""

    tag: str
    text: str
    v_start: int
    v_end: int


@dataclass(frozen=True, slots=True)
class HtmlDocument:
    """Parsed HTML document with clean visible text, blocks, links, and inline marks."""

    title: str
    base_href: str | None
    text: str
    blocks: tuple[HtmlBlock, ...]
    links: tuple[HtmlLink, ...]
    marks: tuple[HtmlMark, ...]


def decode_html_bytes(raw: bytes) -> tuple[str, str]:
    """Decode HTML bytes: a BOM, the first usable `<meta charset>`, ISO-2022-JP, UTF-8, detection, then `cp1252`."""
    head = _HTML_COMMENT_RE.sub("", raw[:4096].decode("latin-1"))
    undeclared: tuple[str, str] | None = None
    for tag in _META_TAG_RE.finditer(head):
        if (match := _CHARSET_RE.search(tag.group(0))) is None:
            continue
        codec = codec_for_label(match.group(1))
        # WHATWG: a meta that names UTF-16 means UTF-8 (a UTF-16 file would have needed a BOM to get this far).
        if codec is None or codec in ("utf-8", "utf_8") or codec.startswith("utf-16"):
            continue
        text, used = decode_text(raw, declared=match.group(1))
        if used == codec:
            return text, used
        # The label did not apply, so this is the result decode_text(raw) gives; keep it instead of decoding again.
        undeclared = text, used
    return undeclared or decode_text(raw)


def resolve_href(raw_href: str, *, page_url: str | None = None, base_href: str | None = None) -> str:
    """Resolve `raw_href` honoring HTML5 first `<base href>`, preserving `#fragment` and non-HTTP schemes."""
    href = raw_href.strip()
    if href.startswith("#"):
        return href
    page = (page_url or "").strip() or None
    base = (base_href or "").strip() or None
    effective = urljoin(page, base) if (page and base) else (base or page)
    return urljoin(effective, href) if effective else href


def _style_mark_tags(style: str) -> tuple[str, ...]:
    found: list[str] = []
    for decl in style.split(";"):
        if ":" not in decl:
            continue
        prop, val = decl.split(":", 1)
        if prop.strip().lower() not in {"text-decoration", "text-decoration-line"}:
            continue
        tokens = {tok.strip().lower() for tok in val.replace("!important", "").split()}
        for css_val, tag in (("line-through", "s"), ("underline", "u")):
            if css_val in tokens and tag not in found:
                found.append(tag)
    return tuple(found)


def _extract_title(doc: Any) -> str:
    for node in doc.css("title"):
        parent = node.parent
        while parent is not None and parent.tag != "svg":
            parent = parent.parent
        if parent is None and (title := " ".join(node.text().split())):
            return title
    return ""


@dataclass(slots=True)
class _OpenMark:
    tag: str
    v_start: int | None = None
    closed: bool = False


class _DomWalker:
    """Iterative Lexbor DOM walker extracting visible text, blocks, links, and inline marks."""

    def __init__(self, *, strip_chrome: bool, mark_tags: frozenset[str], detect_style_marks: bool) -> None:
        self._skip = _ALWAYS_SKIP_TAGS | (_CHROME_TAGS if strip_chrome else frozenset())
        self._mark_tags = mark_tags
        self._style_marks = detect_style_marks
        self._out: list[str] = []
        self._vlen = self._last_v_end = self._pre = 0
        self._sep: str | None = None
        self._blk_stack: list[str] = []
        self._blk: list[int] | None = None
        self._blk_tag = "body"
        self._blocks: list[tuple[str, int, int]] = []
        self._link_stack: list[list[Any]] = []
        self._links: list[tuple[str, int, int]] = []
        self._unstarted: list[_OpenMark] = []
        self._raw_marks: list[tuple[str, int, int]] = []

    def _req_sep(self, sep: str) -> None:
        if self._vlen > 0 and (sep == "\n" or self._sep is None):
            self._sep = sep

    def _flush_block(self) -> None:
        if self._blk is not None and self._blk[1] > self._blk[0]:
            self._blocks.append((self._blk_tag, self._blk[0], self._blk[1]))
        self._blk = None

    def _emit_chunk(self, chunk: str) -> None:
        if self._vlen > 0 and self._sep is not None:
            self._out.append(self._sep)
            self._vlen += 1
            self._sep = None
        v0 = self._vlen
        self._out.append(chunk)
        v1 = self._vlen = self._last_v_end = v0 + len(chunk)
        if self._blk is None:
            self._blk_tag = self._blk_stack[-1] if self._blk_stack else "body"
            self._blk = [v0, v1]
        else:
            self._blk[1] = v1
        for link in self._link_stack:
            if link[1] is None:
                link[1] = v0
            link[2] = v1
        if self._unstarted:
            for mark in self._unstarted:
                if not mark.closed:
                    mark.v_start = v0
            self._unstarted.clear()

    def _emit_text(self, text: str) -> None:
        if not text:
            return
        if self._pre > 0:
            self._emit_chunk(text)
            return
        for match in _WS_TOKEN_RE.finditer(text):
            tok = match.group(0)
            if tok[0].isspace():
                self._req_sep(" ")
            else:
                self._emit_chunk(tok)

    def _open_marks(self, tag: str, node: Any) -> tuple[_OpenMark, ...]:
        tags = [tag] if tag in self._mark_tags else []
        if self._style_marks and (style := node.attrs.get("style")):
            tags.extend(t for t in _style_mark_tags(str(style)) if t in self._mark_tags and t not in tags)
        created = tuple(_OpenMark(tag=t) for t in tags)
        self._unstarted.extend(created)
        return created

    def _enter(self, node: Any, stack: list[tuple[Any, tuple[bool, tuple[_OpenMark, ...]] | None]]) -> None:
        tag: str = node.tag
        if tag == "-text":
            self._emit_text(node.text_content or "")
            return
        if tag.startswith("-") or tag in self._skip or "hidden" in node.attrs:
            return
        if tag == "br":
            self._req_sep("\n")
            return
        if tag == "pre":
            self._pre += 1
        if tag in _BLOCK_TAGS:
            self._flush_block()
            self._req_sep("\n")
            self._blk_stack.append(tag)
        elif tag in _CELL_TAGS:
            self._req_sep(" ")
        opened_link = tag == "a" and (href := node.attrs.get("href")) is not None
        if opened_link:
            self._link_stack.append([str(href), None, None])
        stack.append((node, (opened_link, self._open_marks(tag, node))))
        children: list[Any] = []
        child = node.child
        while child is not None:
            children.append(child)
            child = child.next
        stack.extend((c, None) for c in reversed(children))

    def _leave(self, tag: str, opened_link: bool, marks: tuple[_OpenMark, ...]) -> None:
        if tag == "pre":
            self._pre -= 1
        if opened_link:
            href, v0, v1 = self._link_stack.pop()
            start = self._vlen if v0 is None else v0
            self._links.append((href, start, start if v1 is None else v1))
        for mark in marks:
            mark.closed = True
            if mark.v_start is not None and self._last_v_end > mark.v_start:
                self._raw_marks.append((mark.tag, mark.v_start, self._last_v_end))
        if tag in _BLOCK_TAGS:
            self._flush_block()
            self._req_sep("\n")
            self._blk_stack.pop()
        elif tag in _CELL_TAGS:
            self._req_sep(" ")

    def walk(self, root: Any) -> tuple[str, list[tuple[str, int, int]], list[tuple[str, int, int]], list[tuple[str, int, int]]]:
        if root is not None:
            stack: list[tuple[Any, tuple[bool, tuple[_OpenMark, ...]] | None]] = [(root, None)]
            while stack:
                node, frame = stack.pop()
                self._leave(node.tag, frame[0], frame[1]) if frame is not None else self._enter(node, stack)
        self._flush_block()
        return "".join(self._out), self._blocks, self._links, self._raw_marks


def _finalize_marks(text: str, raw_marks: list[tuple[str, int, int]], *, merge_adjacent: bool) -> tuple[HtmlMark, ...]:
    merged: list[tuple[str, int, int]] = []
    last_by_tag: dict[str, int] = {}
    for tag, v0, v1 in sorted(raw_marks, key=lambda m: (m[1], -m[2], m[0])):
        prev_idx = last_by_tag.get(tag) if merge_adjacent else None
        if prev_idx is not None:
            p_tag, pv0, pv1 = merged[prev_idx]
            if v0 <= pv1 or not text[pv1:v0].strip():
                merged[prev_idx] = (p_tag, pv0, max(pv1, v1))
                continue
        last_by_tag[tag] = len(merged)
        merged.append((tag, v0, v1))
    return tuple(HtmlMark(t, text[v0:v1], v0, v1) for t, v0, v1 in merged)


def parse_html(
    source: str | bytes,
    *,
    page_url: str | None = None,
    strip_chrome: bool = False,
    mark_tags: Iterable[str] = DEFAULT_MARK_TAGS,
    detect_style_marks: bool = False,
    merge_adjacent_marks: bool = True,
) -> HtmlDocument:
    """Parse HTML via `selectolax.lexbor.LexborHTMLParser` into visible text, blocks, links, and inline marks."""
    parser_cls = import_optional("selectolax.lexbor", _INSTALL_HTML_HINT).LexborHTMLParser
    raw = decode_html_bytes(source)[0] if isinstance(source, bytes) else source.removeprefix("\ufeff")
    doc = parser_cls(raw)
    base_node = doc.css_first("base[href]")
    raw_base = None if base_node is None else base_node.attrs.get("href")
    base_href = None if raw_base is None else str(raw_base).strip()
    norm_tags = frozenset(tag.strip().lower() for tag in mark_tags if tag.strip())
    text, raw_blocks, raw_links, raw_marks = _DomWalker(
        strip_chrome=strip_chrome, mark_tags=norm_tags, detect_style_marks=detect_style_marks,
    ).walk(doc.root)
    return HtmlDocument(
        title=_extract_title(doc),
        base_href=base_href,
        text=text,
        blocks=tuple(HtmlBlock(i, t, text[v0:v1], v0, v1) for i, (t, v0, v1) in enumerate(raw_blocks)),
        links=tuple(HtmlLink(h, resolve_href(h, page_url=page_url, base_href=base_href), text[v0:v1]) for h, v0, v1 in raw_links),
        marks=_finalize_marks(text, raw_marks, merge_adjacent=merge_adjacent_marks),
    )


def _load_html(file: Any, tool_name: str) -> tuple[str, str] | None:
    if not isinstance(file, laceleaf.File):
        into = "web_text" if tool_name == "html_text" else tool_name
        raise laceleaf.LaceleafError(
            "invalid_argument",
            f'{tool_name} runs over files; usage: b.run(laceleaf_tools.{tool_name}, over="files", into="{into}")',
        )
    if (file.mime or "").lower() != "text/html" and not (
        Path(file.file).suffix.lower() in _HTML_SUFFIXES or Path(file.path).suffix.lower() in _HTML_SUFFIXES
    ):
        return None
    raw = Path(file.path).read_bytes()
    decoded = decode_html_bytes(raw)
    checked = decoded[0].encode("utf-8") if decoded[1] == "utf-16" else raw
    if b"\x00" in checked:
        raise laceleaf.LaceleafError("corrupt_file", f"{file.file} appears to be a binary file (contains NUL bytes)")
    ctrl = len(checked) - len(checked.translate(None, _C0_NON_WS_BYTES))
    if ctrl * 20 > len(checked):
        raise laceleaf.LaceleafError("corrupt_file", f"{file.file} appears to be a binary file ({ctrl}/{len(checked)} control bytes)")
    return decoded


def _mark_row(idx: int, *, tag: str, text: str, v_start: int, v_end: int, cite: laceleaf.Citation) -> dict[str, Any]:
    return {"key": f"{idx:06d}:{tag}:{v_start}-{v_end}", "mark_index": idx, "tag": tag, "text": text, "v_start": v_start, "v_end": v_end, "cite": cite}


@laceleaf.tool(
    columns={"title": str, "base_href": str, "encoding": str, "text": str, "link_count": int, "mark_count": int, "marks_json": str},
    name="html_text",
)
def html_text(
    file: laceleaf.File,
    *,
    strip_chrome: bool = False,
    mark_tags: tuple[str, ...] = DEFAULT_MARK_TAGS,
    detect_style_marks: bool = False,
    merge_adjacent_marks: bool = True,
) -> list[dict[str, Any]]:
    """Extract clean visible text and document metadata from each HTML file; skips non-HTML files cleanly.

    Writes `file, title, base_href, encoding, text, ...`: `text` is what a reader sees (no tags, scripts, styles or
    comments), decoded from the page's real charset, also an undeclared legacy one such as Shift_JIS or KOI8-R.
    Usage: `b.run(laceleaf_tools.html_text, over="files", into="web")`, then
    `b.search(["page_text", "web"], q, snippets=True)`; `match_spans` offsets index `text`. Needs `laceleaf[html]`.
    """
    if (loaded := _load_html(file, "html_text")) is None:
        return []
    raw_text, encoding = loaded
    doc = parse_html(raw_text, strip_chrome=strip_chrome, mark_tags=mark_tags, detect_style_marks=detect_style_marks, merge_adjacent_marks=merge_adjacent_marks)
    marks_json = json.dumps([{"tag": m.tag, "text": m.text, "v_start": m.v_start, "v_end": m.v_end} for m in doc.marks], ensure_ascii=False)
    return [{
        "title": doc.title, "base_href": doc.base_href, "encoding": encoding, "text": doc.text,
        "link_count": len(doc.links), "mark_count": len(doc.marks), "marks_json": marks_json, "cite": file.cite(),
    }]


@laceleaf.tool(columns={"passage_index": int, "tag": str, "text": str, "v_start": int, "v_end": int}, name="html_passages")
def html_passages(file: laceleaf.File, *, strip_chrome: bool = False, min_chars: int = 1) -> list[dict[str, Any]]:
    """Emit one cited row per non-empty HTML block/passage; skips non-HTML files cleanly."""
    if type(min_chars) is not int or min_chars < 0:
        raise laceleaf.LaceleafError("invalid_argument", f"min_chars must be a non-negative integer, not {min_chars!r}")
    if (loaded := _load_html(file, "html_passages")) is None:
        return []
    doc = parse_html(loaded[0], strip_chrome=strip_chrome)
    return [
        {"key": f"{b.index:06d}", "passage_index": b.index, "tag": b.tag, "text": b.text, "v_start": b.v_start, "v_end": b.v_end, "cite": file.cite()}
        for b in doc.blocks if len(b.text) >= min_chars
    ]


@laceleaf.tool(columns={"mark_index": int, "tag": str, "text": str, "v_start": int, "v_end": int}, name="html_marks")
def html_marks(
    unit: laceleaf.Row | laceleaf.File,
    *,
    mark_tags: tuple[str, ...] = DEFAULT_MARK_TAGS,
    detect_style_marks: bool | None = None,
    strip_chrome: bool | None = None,
    merge_adjacent_marks: bool | None = None,
) -> list[dict[str, Any]]:
    """Emit one row per logical inline mark over `html_text` rows (`TextSpan`) or HTML files (`WholeFile`)."""
    allowed = frozenset(tag.strip().lower() for tag in mark_tags if tag.strip())
    if isinstance(unit, laceleaf.Row):
        bad = [k for k, v in (("detect_style_marks", detect_style_marks), ("strip_chrome", strip_chrome), ("merge_adjacent_marks", merge_adjacent_marks)) if v is not None]
        if bad:
            raise laceleaf.LaceleafError("invalid_config", f"html_marks cannot apply parse option(s) ({', '.join(bad)}) over html_text rows; pass them on html_text(...) instead")
        if "marks_json" not in unit or "text" not in unit:
            raise laceleaf.LaceleafError("invalid_argument", "html_marks over rows requires an html_text layer with 'text' and 'marks_json'")
        if not (raw_json := unit["marks_json"]):
            return []
        rows = [it for it in json.loads(str(raw_json)) if not allowed or str(it["tag"]).lower() in allowed]
        return [
            _mark_row(i, tag=str(it["tag"]).lower(), text=str(it["text"]), v_start=int(it["v_start"]), v_end=int(it["v_end"]), cite=unit.cite(start=int(it["v_start"]), end=int(it["v_end"]), field="text"))
            for i, it in enumerate(rows)
        ]
    if (loaded := _load_html(unit, "html_marks")) is None:
        return []
    doc = parse_html(
        loaded[0],
        strip_chrome=False if strip_chrome is None else strip_chrome,
        mark_tags=mark_tags,
        detect_style_marks=False if detect_style_marks is None else detect_style_marks,
        merge_adjacent_marks=True if merge_adjacent_marks is None else merge_adjacent_marks,
    )
    return [_mark_row(i, tag=m.tag, text=m.text, v_start=m.v_start, v_end=m.v_end, cite=unit.cite()) for i, m in enumerate(doc.marks)]


@laceleaf.tool(
    columns={"link_index": int, "base_href": str, "raw_href": str, "resolved_href": str, "anchor_text": str},
    name="html_links",
    reference_args=("page_url_ref",),
)
def html_links(
    file: laceleaf.File,
    *,
    page_url_ref: str | None = None,
    url_column: str = "url",
    default_page_url: str | None = None,
    strip_chrome: bool = False,
) -> list[dict[str, Any]]:
    """Emit one cited row per `<a href=...>` link, resolving `<base href>` and optional per-file `page_url_ref`."""
    if (loaded := _load_html(file, "html_links")) is None:
        return []
    page_url = default_page_url
    if page_url_ref is not None:
        ref_rows = file.reference_rows(page_url_ref)
        if ref_rows and (candidate := ref_rows[0].get(url_column)) is not None and str(candidate).strip():
            page_url = str(candidate).strip()
    doc = parse_html(loaded[0], page_url=page_url, strip_chrome=strip_chrome)
    return [
        {"key": f"{i:06d}", "link_index": i, "base_href": doc.base_href, "raw_href": lk.raw_href, "resolved_href": lk.resolved_href, "anchor_text": lk.text, "cite": file.cite()}
        for i, lk in enumerate(doc.links)
    ]
