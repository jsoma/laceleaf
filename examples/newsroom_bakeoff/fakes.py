"""Offline stand-ins for billed tools with exact call counters for the newsroom examples.

Module-level tools with JSON settings let a later Python process refresh recipes without redefining them.
"""
from __future__ import annotations

from collections import Counter
from typing import Any

import laceleaf

CALLS: Counter[str] = Counter()


@laceleaf.tool(columns={"text": str})
def ocr(page: laceleaf.Page, *, engine: str) -> dict[str, Any]:
    """Pretend OCR: one call per page, counted per engine."""
    CALLS[engine] += 1
    text = page.text() or f"{page.file} page {page.number}"
    return {"text": text, "cite": page.cite(bbox=(0.1, 0.1, 0.9, 0.2))}


@laceleaf.tool(columns={"name": str})
def extract(page: laceleaf.Page, *, model: str, label: str) -> dict[str, Any]:
    """Pretend LLM extraction from the page's OCR row (the single `using=` layer), counted per model."""
    CALLS[model] += 1
    (rows,) = page.using.values()
    return {"name": f"{label} on page {page.number}", "cite": rows[0]["cite"]}


@laceleaf.tool(columns={"text": str})
def describe(clip: laceleaf.Clip) -> dict[str, Any]:
    """Pretend captioning of a media window."""
    CALLS["caption"] += 1
    text = "closing remarks" if clip.t0 >= 1 else "opening remarks"
    return {"text": text, "cite": clip.cite(text)}


@laceleaf.tool(columns={"pages": int})
def count_pages(file: laceleaf.File) -> dict[str, Any]:
    CALLS["count_pages"] += 1
    return {"pages": file.page_count, "cite": file.cite(page=1) if file.page_count else file.cite()}
