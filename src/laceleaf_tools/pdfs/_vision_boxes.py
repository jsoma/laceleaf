"""Box coordinate dialects for vision models: which field, axis order and coordinate space each model family is
asked for, and the image size a pixel-space model must be sent so its pixels are pixels of that image.

The dialect is declared per model and never guessed from the values a model returns: `[100, 200, 300, 400]` means
different boxes in Gemini's `[ymin, xmin, ymax, xmax]` per mille and in Claude's `[x0, y0, x1, y1]` pixels.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Literal


@dataclass(frozen=True)
class BoxDialect:
    """How one model family writes an axis-aligned box. `space` is `"pixel"` (in the image sent) or `"per_mille"`
    (0-1000 of image width and height). Pixel-space families declare the provider's resize limits, so the image
    can be sent already inside them."""

    name: str
    field: str
    order: Literal["xyxy", "yxyx"]
    space: Literal["pixel", "per_mille"]
    max_edge: int | None = None
    max_short_edge: int | None = None
    patch: int | None = None
    max_patches: int | None = None
    detail: str | None = None


# Gemini: box_2d = [ymin, xmin, ymax, xmax] normalized to 0-1000 (Google's object-detection docs).
GEMINI = BoxDialect("gemini-yxyx-1000", "box_2d", "yxyx", "per_mille")
# Claude: pixels of the image it processes, resized to fit the long-edge and 28 px visual-token limits; Claude 4.7
# and later use the high-resolution tier (Anthropic's vision-coordinates guide).
CLAUDE = BoxDialect("claude-pixel", "bbox_pixels_xyxy", "xyxy", "pixel", max_edge=1568, patch=28, max_patches=1568)
CLAUDE_HIGH_RES = BoxDialect(
    "claude-pixel-high", "bbox_pixels_xyxy", "xyxy", "pixel", max_edge=2576, patch=28, max_patches=4784,
)
# GPT-5 at detail=high: tiled, long edge 2048 then short edge 768. GPT-5.6 / GPT-6: 32 px patches, 2500 of them.
OPENAI_GPT5 = BoxDialect(
    "openai-gpt5-pixel", "bbox_pixels_xyxy", "xyxy", "pixel", max_edge=2048, max_short_edge=768, detail="high",
)
OPENAI_PATCH = BoxDialect(
    "openai-patch-pixel", "bbox_pixels_xyxy", "xyxy", "pixel",
    max_edge=2048, patch=32, max_patches=2500, detail="high",
)
# Qwen3-VL: bbox_2d = [x1, y1, x2, y2] relative 0-1000.
QWEN3_VL = BoxDialect("qwen3-vl-xyxy-1000", "bbox_2d", "xyxy", "per_mille")
# Anything else gets an explicitly named field, so a reply in some native dialect is not mistaken for this one.
GENERIC = BoxDialect("generic-xyxy-1000", "bbox_xyxy_1000", "xyxy", "per_mille")

_CLAUDE_VERSION = re.compile(r"claude-(?:[a-z]+-)?(\d+)(?:[-.](\d+))?")


def _claude_dialect(name: str) -> BoxDialect:
    m = _CLAUDE_VERSION.match(name)
    if m is None:
        return CLAUDE
    major, minor = int(m.group(1)), int(m.group(2) or 0)
    if minor > 99:   # a date suffix such as claude-sonnet-4-20250514
        minor = 0
    return CLAUDE_HIGH_RES if (major, minor) >= (4, 7) else CLAUDE


def box_dialect(model: str) -> BoxDialect:
    """The box dialect to ask `model` (a LiteLLM `provider/name`, optionally `openrouter/`-prefixed) for."""
    parts = model.strip().lower().split("/")
    if parts and parts[0] == "openrouter":
        parts = parts[1:]
    if len(parts) < 2:
        return GENERIC
    provider, name = parts[0], "/".join(parts[1:])
    if provider in ("anthropic", "bedrock", "vertex_ai") and "claude-" in name:
        return _claude_dialect(name[name.index("claude-"):])
    families = (
        (provider in ("gemini", "google", "vertex_ai") and name.startswith("gemini-"), GEMINI),
        (provider == "openai" and name in ("gpt-5", "gpt-5-mini"), OPENAI_GPT5),
        (provider == "openai" and name.startswith(("gpt-5.6", "gpt-6")), OPENAI_PATCH),
        (provider == "qwen" and name.startswith("qwen3-vl"), QWEN3_VL),
    )
    return next((dialect for matches, dialect in families if matches), GENERIC)


def send_size(dialect: BoxDialect, width: int, height: int) -> tuple[int, int]:
    """The image's own size, or the largest aspect-preserving size within a pixel-space provider's limits. A pixel-space
    model sent this size does not resize the image again, so the pixels it answers in are pixels of the image sent."""
    def pad(v: int) -> int:
        return math.ceil(v / dialect.patch) * dialect.patch if dialect.patch else v

    def fits(w: int, h: int) -> bool:
        if dialect.max_edge is not None and max(pad(w), pad(h)) > dialect.max_edge:
            return False
        if dialect.max_short_edge is not None and min(w, h) > dialect.max_short_edge:
            return False
        if dialect.patch and dialect.max_patches is not None:
            return math.ceil(w / dialect.patch) * math.ceil(h / dialect.patch) <= dialect.max_patches
        return True

    if fits(width, height):
        return width, height
    if height > width:
        h, w = send_size(dialect, height, width)
        return w, h
    aspect = width / height
    lo, hi = 1, width   # lo fits, hi does not
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if fits(mid, max(round(mid / aspect), 1)):
            lo = mid
        else:
            hi = mid
    return lo, max(round(lo / aspect), 1)


def box_instruction(dialect: BoxDialect) -> str:
    order = "[x_min, y_min, x_max, y_max]" if dialect.order == "xyxy" else "[y_min, x_min, y_max, x_max]"
    space = (
        "pixel coordinates in the supplied image" if dialect.space == "pixel"
        else "integers from 0 to 1000 normalized to the image width (x) and height (y)"
    )
    return f'Put each box in "{dialect.field}" as {order}, using {space}.'


def decode_box(dialect: BoxDialect, raw: Any, *, width: int, height: int) -> tuple[float, float, float, float] | None:
    """`raw` as `(x0, y0, x1, y1)` normalized to [0, 1], or None when it is not four finite numbers forming a
    non-degenerate box inside the image in the dialect's own space."""
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        return None
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in raw):
        return None
    vals = [float(v) for v in raw]
    if not all(math.isfinite(v) for v in vals):
        return None
    x0, y0, x1, y1 = vals if dialect.order == "xyxy" else (vals[1], vals[0], vals[3], vals[2])
    sx, sy = (float(width), float(height)) if dialect.space == "pixel" else (1000.0, 1000.0)
    if not (0 <= x0 < x1 <= sx and 0 <= y0 < y1 <= sy):
        return None
    return x0 / sx, y0 / sy, x1 / sx, y1 / sy
