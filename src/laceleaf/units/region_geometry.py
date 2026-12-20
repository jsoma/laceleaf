"""Shared 2D spatial box geometry helpers for `Region`, `laceleaf_tools.extract`, and `laceleaf_tools.pdfs.ocr`.

Single source of truth for pixel snapping, crop-local <-> full-page/full-image affine coordinate
remapping, and strict box containment checks.
"""
from __future__ import annotations

from collections.abc import Sequence

from ..errors import LaceleafError
from .locations import Box, _parse_finite_float

STRICT_CONTAINMENT_EPS: float = 1e-9
OCR_CONTAINMENT_EPS: float = STRICT_CONTAINMENT_EPS
CHAR_CONTAINMENT_EPS: float = 1e-6


def crop_pixel_bounds(width: int, height: int, box: Box) -> tuple[int, int, int, int]:
    """Pixel-snap a normalized `Box` onto a `(width, height)` image without bleeding into adjacent regions."""
    px0 = max(0, min(width - 1, round(box.x0 * width)))
    py0 = max(0, min(height - 1, round(box.y0 * height)))
    px1 = max(px0 + 1, min(width, round(box.x1 * width)))
    py1 = max(py0 + 1, min(height, round(box.y1 * height)))
    return px0, py0, px1, py1


def remap_box_to_page(outer: Box, local: Sequence[object]) -> tuple[float, float, float, float]:
    """Affinely remap a crop-local normalized `[0, 1]` box into `outer`'s full-page/full-image coordinates."""
    if not isinstance(local, (tuple, list)) or len(local) != 4:
        raise LaceleafError("citation_mismatch", "bbox must be a 4-element tuple or list (x0, y0, x1, y1)")
    msg = "bbox coordinates must be finite real numbers in [0, 1]"
    bx0, by0, bx1, by1 = (_parse_finite_float(v, msg) for v in local)
    if not (0.0 <= bx0 < bx1 <= 1.0 and 0.0 <= by0 < by1 <= 1.0):
        raise LaceleafError(
            "citation_mismatch",
            f"box {(bx0, by0, bx1, by1)!r} must satisfy 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1",
        )
    rw, rh = outer.x1 - outer.x0, outer.y1 - outer.y0
    fx0 = max(outer.x0, min(outer.x1, outer.x0 + bx0 * rw))
    fy0 = max(outer.y0, min(outer.y1, outer.y0 + by0 * rh))
    fx1 = max(outer.x0, min(outer.x1, outer.x0 + bx1 * rw))
    fy1 = max(outer.y0, min(outer.y1, outer.y0 + by1 * rh))
    return (fx0, fy0, fx1, fy1)


def remap_crop_rect_to_page(
    outer: Box,
    local_rect: tuple[float, float, float, float],
) -> tuple[float, float, float, float] | None:
    """Affinely remap a validated crop-local `(x0, y0, x1, y1)` rect into `outer`, returning None if degenerate."""
    bx0, by0, bx1, by1 = local_rect
    rw, rh = outer.x1 - outer.x0, outer.y1 - outer.y0
    fx0 = max(outer.x0, min(outer.x1, outer.x0 + bx0 * rw))
    fy0 = max(outer.y0, min(outer.y1, outer.y0 + by0 * rh))
    fx1 = max(outer.x0, min(outer.x1, outer.x0 + bx1 * rw))
    fy1 = max(outer.y0, min(outer.y1, outer.y0 + by1 * rh))
    if not (0.0 <= fx0 < fx1 <= 1.0 and 0.0 <= fy0 < fy1 <= 1.0):
        return None
    return (fx0, fy0, fx1, fy1)


def box_fully_inside(
    outer: Box,
    inner: Box | tuple[float, float, float, float],
    *,
    eps: float = STRICT_CONTAINMENT_EPS,
) -> bool:
    """True when `inner` lies completely inside `outer` within tolerance `eps` (straddling boxes return False)."""
    ix0, iy0, ix1, iy1 = inner.rect if isinstance(inner, Box) else inner
    return (
        ix0 >= outer.x0 - eps
        and iy0 >= outer.y0 - eps
        and ix1 <= outer.x1 + eps
        and iy1 <= outer.y1 + eps
    )
