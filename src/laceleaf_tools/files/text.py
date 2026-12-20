"""`plain_text`: the text of each plain-text note (`.txt`, `.md`), decoded the way `html_text` decodes web pages."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import laceleaf
from laceleaf.media.textenc import decode_text

__all__ = ["plain_text"]

TEXT_SUFFIXES = frozenset({".txt", ".text", ".md", ".markdown"})
_TEXT_MIMES = frozenset({"text/plain", "text/markdown"})
_C0_NON_WS_BYTES = bytes(b for b in range(0x20) if b not in (0x09, 0x0A, 0x0C, 0x0D, 0x1B))


@laceleaf.tool(columns={"encoding": str, "text": str}, name="plain_text")
def plain_text(file: laceleaf.File) -> list[dict[str, Any]]:
    """The whole text of each `.txt`/`.md` note, one row per file; skips other files.

    Bytes are decoded like `laceleaf_tools.decode_html_bytes`: a BOM, UTF-8, a detected legacy codec such as
    Shift_JIS, then cp1252, with undefined bytes replaced. `encoding` names the codec used. Line ends are kept as
    stored, so `search(..., snippets=True)` `match_spans` and `b.cite(row["unit_ref"], quote=...)` offsets index
    `text` directly. `File.text()` returns the same text.
    Usage: `b.run(laceleaf_tools.plain_text, over="files", into="notes")`, then `b["notes"].search(q, snippets=True)`.
    """
    if not isinstance(file, laceleaf.File):
        raise laceleaf.LaceleafError(
            "invalid_argument", 'plain_text runs over files; usage: b.run(laceleaf_tools.plain_text, over="files", into="notes")'
        )
    if Path(file.file).suffix.lower() not in TEXT_SUFFIXES and (file.mime or "").lower() not in _TEXT_MIMES:
        return []
    raw = Path(file.path).read_bytes()
    text, encoding = decode_text(raw)
    checked = text.encode("utf-8") if encoding.startswith("utf-16") or encoding.startswith("utf-32") else raw
    if b"\x00" in checked or (len(checked) - len(checked.translate(None, _C0_NON_WS_BYTES))) * 20 > len(checked):
        raise laceleaf.LaceleafError("corrupt_file", f"{file.file} does not look like a text file (control bytes)")
    # a span over the text, like page rows, so a hit can be narrowed to the matched words with the same offsets
    cite = file.cite(start=0, end=len(text)) if text and file.kind == "text" else file.cite()
    return [{"encoding": encoding, "text": text, "cite": cite}]
