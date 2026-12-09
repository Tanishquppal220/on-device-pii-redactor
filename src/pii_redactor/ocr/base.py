"""Pluggable OCR backend protocol and shared box/word-splitting helpers."""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from pii_redactor.models import BoundingBox, WordBox
from pii_redactor.prep import PreparedImage

_TOKEN_RE = re.compile(r"\S+")


@runtime_checkable
class OCRBackend(Protocol):
    """Interface for local OCR engines returning original-pixel WordBoxes."""

    @property
    def name(self) -> str:
        """Human-readable identifier of the OCR backend."""
        ...

    def extract_words(self, prepared: PreparedImage) -> list[WordBox]:
        """Run OCR on a prepared image and return WordBoxes in original coordinates."""
        ...


def box_iou(a: BoundingBox, b: BoundingBox) -> float:
    """Compute Intersection-over-Union between two bounding boxes."""
    ix1 = max(a.x, b.x)
    iy1 = max(a.y, b.y)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    union = a.area + b.area - inter
    return inter / union if union > 0 else 0.0


def box_containment(a: BoundingBox, b: BoundingBox) -> float:
    """Return intersection area divided by the smaller box's area."""
    ix1 = max(a.x, b.x)
    iy1 = max(a.y, b.y)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    min_area = min(a.area, b.area)
    return inter / min_area if min_area > 0 else 0.0


def deduplicate_word_boxes(
    primary: Sequence[WordBox],
    secondary: Sequence[WordBox],
    *,
    iou_threshold: float = 0.5,
    containment_threshold: float = 0.85,
) -> list[WordBox]:
    """Merge primary and secondary OCR passes, suppressing overlapping duplicates."""
    # Prefer higher confidence; break near-ties in favor of primary pass (tag 1 > 0).
    tagged: list[tuple[float, int, WordBox]] = [
        (word.confidence, 1, word) for word in primary
    ] + [(word.confidence, 0, word) for word in secondary]
    tagged.sort(key=lambda item: (item[0], item[1]), reverse=True)

    kept: list[WordBox] = []
    for _, _, candidate in tagged:
        if any(
            box_iou(candidate.box, existing.box) >= iou_threshold
            or box_containment(candidate.box, existing.box) >= containment_threshold
            for existing in kept
        ):
            continue
        kept.append(candidate)
    return kept


def polygon_to_xywh(polygon: Sequence[Sequence[float]]) -> tuple[float, float, float, float] | None:
    """Convert a polygon of (x, y) points into an axis-aligned (x, y, width, height) tuple."""
    if not polygon:
        return None
    xs = [float(pt[0]) for pt in polygon]
    ys = [float(pt[1]) for pt in polygon]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    w = max_x - min_x
    h = max_y - min_y
    if w <= 0.0 or h <= 0.0:
        return None
    return (min_x, min_y, w, h)


def _polygon_center(polygon: Sequence[Sequence[float]]) -> tuple[float, float]:
    """Compute arithmetic centroid of a polygon."""
    n = len(polygon)
    return (
        sum(float(pt[0]) for pt in polygon) / n,
        sum(float(pt[1]) for pt in polygon) / n,
    )


def _resolve_reading_basis(
    phrase_polygon: Sequence[Sequence[float]] | None,
    ordered_char_polys: Sequence[Sequence[Sequence[float]]] | None,
    is_upside_down: bool,
) -> tuple[float, float, float, float]:
    """Return orthonormal reading-direction basis (ux, uy, vx, vy) in image space."""
    dx, dy = 1.0, 0.0
    resolved = False

    if ordered_char_polys is not None and len(ordered_char_polys) >= 2:
        c0 = _polygon_center(ordered_char_polys[0])
        c1 = _polygon_center(ordered_char_polys[-1])
        cand_dx = c1[0] - c0[0]
        cand_dy = c1[1] - c0[1]
        if math.hypot(cand_dx, cand_dy) > 1e-3:
            dx, dy = cand_dx, cand_dy
            resolved = True

    if not resolved and phrase_polygon is not None and len(phrase_polygon) >= 4:
        p0, p1, p2 = phrase_polygon[0], phrase_polygon[1], phrase_polygon[2]
        e1_dx = float(p1[0]) - float(p0[0])
        e1_dy = float(p1[1]) - float(p0[1])
        e2_dx = float(p2[0]) - float(p1[0])
        e2_dy = float(p2[1]) - float(p1[1])
        if math.hypot(e2_dx, e2_dy) > math.hypot(e1_dx, e1_dy):
            dx, dy = e2_dx, e2_dy
        else:
            dx, dy = e1_dx, e1_dy
        if (not is_upside_down and dx < -1e-6) or (is_upside_down and dx > 1e-6):
            dx, dy = -dx, -dy

    norm = math.hypot(dx, dy)
    if norm <= 1e-6:
        return (1.0, 0.0, 0.0, 1.0)
    ux, uy = dx / norm, dy / norm
    # Perpendicular "down" vector (90 deg CW in screen coords where +x is right, +y is down).
    vx, vy = -uy, ux
    return (ux, uy, vx, vy)


def _oriented_quad_from_points(
    points: Sequence[Sequence[float]],
    basis: tuple[float, float, float, float],
) -> list[tuple[float, float]]:
    """Build tight 4-corner polygon aligned with (ux, uy, vx, vy) enclosing points."""
    ux, uy, vx, vy = basis
    us = [float(pt[0]) * ux + float(pt[1]) * uy for pt in points]
    vs = [float(pt[0]) * vx + float(pt[1]) * vy for pt in points]
    u_min, u_max = min(us), max(us)
    v_min, v_max = min(vs), max(vs)
    return _uv_bounds_to_quad(u_min, u_max, v_min, v_max, basis)


def _uv_bounds_to_quad(
    u_min: float,
    u_max: float,
    v_min: float,
    v_max: float,
    basis: tuple[float, float, float, float],
) -> list[tuple[float, float]]:
    """Reconstruct [tl, tr, br, bl] quad corners from (u, v) projections."""
    ux, uy, vx, vy = basis
    return [
        (u_min * ux + v_min * vx, u_min * uy + v_min * vy),
        (u_max * ux + v_min * vx, u_max * uy + v_min * vy),
        (u_max * ux + v_max * vx, u_max * uy + v_max * vy),
        (u_min * ux + v_max * vx, u_min * uy + v_max * vy),
    ]


def split_phrase_into_words(
    text: str,
    phrase_xywh: tuple[float, float, float, float],
    confidence: float,
    prepared: PreparedImage,
    char_polygons: Sequence[Sequence[Sequence[float]]] | None = None,
    phrase_polygon: Sequence[Sequence[float]] | None = None,
    is_upside_down: bool = False,
) -> list[WordBox]:
    """Split a phrase-level OCR result into word-level WordBoxes with oriented polygons."""
    if not text or not text.strip():
        return []

    px, py, pw, ph = phrase_xywh
    total_chars = len(text)
    has_exact_chars = char_polygons is not None and len(char_polygons) == total_chars
    ordered_char_polys: Sequence[Sequence[Sequence[float]]] | None = None
    if has_exact_chars and char_polygons is not None:
        ordered_char_polys = list(reversed(char_polygons)) if is_upside_down else char_polygons

    basis = _resolve_reading_basis(phrase_polygon, ordered_char_polys, is_upside_down)
    clamped_conf = max(0.0, min(1.0, float(confidence)))

    # Precompute phrase (u, v) bounds for oriented proportional fallback if needed.
    ux, uy, vx, vy = basis
    fallback_pts: Sequence[Sequence[float]] = (
        phrase_polygon
        if phrase_polygon is not None and len(phrase_polygon) >= 3
        else ((px, py), (px + pw, py), (px + pw, py + ph), (px, py + ph))
    )
    f_us = [float(pt[0]) * ux + float(pt[1]) * uy for pt in fallback_pts]
    f_vs = [float(pt[0]) * vx + float(pt[1]) * vy for pt in fallback_pts]
    phrase_u_min, phrase_u_max = min(f_us), max(f_us)
    phrase_v_min, phrase_v_max = min(f_vs), max(f_vs)
    phrase_u_span = max(1.0, phrase_u_max - phrase_u_min)

    words: list[WordBox] = []
    for match in _TOKEN_RE.finditer(text):
        token = match.group(0)
        start, end = match.start(), match.end()

        oriented_quad: list[tuple[float, float]] | None = None
        if ordered_char_polys is not None:
            token_points = [pt for poly in ordered_char_polys[start:end] for pt in poly]
            if token_points:
                oriented_quad = _oriented_quad_from_points(token_points, basis)

        if oriented_quad is None:
            u0 = phrase_u_min + (start / total_chars) * phrase_u_span
            u1 = phrase_u_min + (end / total_chars) * phrase_u_span
            oriented_quad = _uv_bounds_to_quad(
                u0,
                max(u0 + 1.0, u1),
                phrase_v_min,
                phrase_v_max,
                basis,
            )

        xywh = polygon_to_xywh(oriented_quad)
        if xywh is None:
            continue
        mapped_box = prepared.map_box_to_original(xywh[0], xywh[1], xywh[2], xywh[3])
        if mapped_box is None:
            continue
        mapped_poly = prepared.map_polygon_to_original(oriented_quad)
        words.append(
            WordBox(
                text=token,
                box=mapped_box,
                confidence=clamped_conf,
                polygon=mapped_poly,
            )
        )
    return words


def extract_with_dark_fallback(
    prepared: PreparedImage,
    run_fn: Callable[[NDArray[np.uint8], PreparedImage], list[WordBox]],
) -> list[WordBox]:
    """Run OCR on primary RGB image and merge dark-mode inverted pass when present."""
    primary_words = run_fn(prepared.ocr_rgb, prepared)
    if prepared.dark_variant_rgb is None:
        return primary_words
    secondary_words = run_fn(prepared.dark_variant_rgb, prepared)
    return deduplicate_word_boxes(primary_words, secondary_words)
