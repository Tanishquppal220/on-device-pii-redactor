"""Shared geometry helpers for PII and credential detectors."""

from __future__ import annotations

import math
from collections.abc import Sequence

from pii_redactor.models import BoundingBox, Polygon, TextLine, WordBox

_NARROW_CHARS: frozenset[str] = frozenset("Iijl!|.:;, ")
_SEMI_NARROW_CHARS: frozenset[str] = frozenset("frt")
_WIDE_CHARS: frozenset[str] = frozenset("WMmw@%")
_UPPER_CHARS: frozenset[str] = frozenset("ABCDEFGHJKLNOPQRSTUVXYZ")


def _char_width_weight(ch: str) -> float:
    """Estimate proportional glyph advance weight for horizontal sub-word slicing."""
    if ch in _NARROW_CHARS:
        return 0.45
    if ch in _SEMI_NARROW_CHARS:
        return 0.65
    if ch in _WIDE_CHARS:
        return 1.35
    if ch in _UPPER_CHARS:
        return 1.10
    return 0.95


def _weighted_slice_ratios(text: str, start: int, end: int) -> tuple[float, float]:
    """Compute cumulative glyph-width slice ratios [r0, r1] with a 0.6-char safety margin."""
    weights = [_char_width_weight(ch) for ch in text]
    total_w = sum(weights)
    if total_w <= 1e-6:
        text_len = len(text)
        return (start / text_len, end / text_len)

    prefix_w = sum(weights[:start])
    end_w = total_w if end >= len(text) else sum(weights[:end])

    if start > 2:
        # Apply a 0.6-char safety margin while keeping the prefix label unmasked.
        label_w = sum(weights[: start - 1])
        start_w = max(label_w + 0.05, prefix_w - 0.6)
    elif start > 0:
        start_w = max(0.05 * weights[0], prefix_w - 0.6)
    else:
        start_w = 0.0

    r0 = max(0.0, min(1.0, start_w / total_w))
    r1 = max(r0, min(1.0, end_w / total_w))
    return (r0, r1)


def _word_reading_basis(word: WordBox) -> tuple[float, float, float, float]:
    """Return unit reading basis (ux, uy, vx, vy) for a WordBox."""
    if word.polygon is not None and len(word.polygon) >= 2:
        dx = float(word.polygon[1][0] - word.polygon[0][0])
        dy = float(word.polygon[1][1] - word.polygon[0][1])
        norm = math.hypot(dx, dy)
        if norm > 1e-6:
            ux, uy = dx / norm, dy / norm
            return (ux, uy, -uy, ux)
    return (1.0, 0.0, 0.0, 1.0)


def _quad_and_box_from_uv(
    u0: float,
    u1: float,
    v0: float,
    v1: float,
    basis: tuple[float, float, float, float],
) -> tuple[BoundingBox, Polygon]:
    """Convert oriented (u, v) bounds to integer Polygon and enclosing BoundingBox."""
    ux, uy, vx, vy = basis
    corners: Polygon = (
        (max(0, round(u0 * ux + v0 * vx)), max(0, round(u0 * uy + v0 * vy))),
        (max(0, round(u1 * ux + v0 * vx)), max(0, round(u1 * uy + v0 * vy))),
        (max(0, round(u1 * ux + v1 * vx)), max(0, round(u1 * uy + v1 * vy))),
        (max(0, round(u0 * ux + v1 * vx)), max(0, round(u0 * uy + v1 * vy))),
    )
    xs = [pt[0] for pt in corners]
    ys = [pt[1] for pt in corners]
    bx1, by1 = min(xs), min(ys)
    bw = max(1, max(xs) - bx1)
    bh = max(1, max(ys) - by1)
    return (BoundingBox(x=bx1, y=by1, width=bw, height=bh), corners)


def slice_word_geometry(
    word: WordBox,
    start: int,
    end: int,
) -> tuple[BoundingBox, Polygon | None]:
    """Slice a WordBox horizontally along its reading basis to char range [start, end)."""
    text_len = len(word.text)
    clamped_start = max(0, min(start, text_len))
    clamped_end = max(0, min(end, text_len))
    if clamped_end <= clamped_start:
        raise ValueError(f"Invalid word slice [{start}, {end}) for length {text_len}")

    if clamped_start == 0 and clamped_end == text_len:
        return (word.box, word.polygon)

    basis = _word_reading_basis(word)
    ux, uy, vx, vy = basis

    # Use exact per-character polygons if attached to the WordBox.
    char_polys = getattr(word, "char_polygons", None)
    if isinstance(char_polys, Sequence) and len(char_polys) == text_len:
        pts: list[tuple[float, float]] = []
        for poly in char_polys[clamped_start:clamped_end]:
            if isinstance(poly, Sequence):
                for pt in poly:
                    if isinstance(pt, Sequence) and len(pt) >= 2:
                        pts.append((float(pt[0]), float(pt[1])))
        if pts:
            us = [px * ux + py * uy for px, py in pts]
            vs = [px * vx + py * vy for px, py in pts]
            u0, u1 = min(us), max(us)
            v0, v1 = min(vs), max(vs)
            return _quad_and_box_from_uv(u0, max(u0 + 1.0, u1), v0, max(v0 + 1.0, v1), basis)

    r0, r1 = _weighted_slice_ratios(word.text, clamped_start, clamped_end)

    if word.polygon is not None and len(word.polygon) >= 3:
        us = [pt[0] * ux + pt[1] * uy for pt in word.polygon]
        vs = [pt[0] * vx + pt[1] * vy for pt in word.polygon]
        u_min, u_max = min(us), max(us)
        v_min, v_max = min(vs), max(vs)
        u_span = u_max - u_min
        if u_span > 1e-6:
            sub_u0 = u_min + r0 * u_span
            sub_u1 = u_min + r1 * u_span
            if clamped_start > 0 and u_span >= 2.0:
                sub_u0 = max(u_min + 1.0, sub_u0)
            sub_u0 = min(sub_u0, max(u_min, u_max - 1.0))
            sub_u1 = max(sub_u0 + 1.0, min(u_max, sub_u1))
            return _quad_and_box_from_uv(sub_u0, sub_u1, v_min, max(v_min + 1.0, v_max), basis)

    bx = word.box.x
    bw = word.box.width
    x1 = bx + round(r0 * bw)
    x2 = bx + round(r1 * bw)
    if clamped_start > 0 and bw >= 2:
        x1 = max(bx + 1, x1)
    x1 = min(x1, word.box.x2 - 1)
    x2 = max(x1 + 1, min(word.box.x2, x2))
    return (BoundingBox(x=x1, y=word.box.y, width=x2 - x1, height=word.box.height), None)


def geometry_for_char_range(
    line: TextLine,
    start: int,
    end: int,
) -> tuple[BoundingBox, Polygon | None] | None:
    """Map TextLine character range [start, end) to tight geometry, slicing partial words."""
    if start < 0 or end <= start:
        raise ValueError(f"Invalid character range [{start}, {end})")

    sliced_words: list[WordBox] = []
    for span in line.spans:
        if span.start >= end or span.end <= start:
            continue
        word = line.words[span.word_index]
        local_start = max(0, start - span.start)
        local_end = min(len(word.text), end - span.start)
        if local_start >= local_end:
            continue
        if local_start == 0 and local_end == len(word.text):
            sliced_words.append(word)
        else:
            sub_box, sub_poly = slice_word_geometry(word, local_start, local_end)
            sliced_words.append(
                WordBox(
                    text=word.text[local_start:local_end],
                    box=sub_box,
                    confidence=word.confidence,
                    polygon=sub_poly,
                )
            )
    if not sliced_words:
        return None
    return merge_word_geometry(sliced_words)


def merge_word_geometry(words: Sequence[WordBox]) -> tuple[BoundingBox, Polygon | None]:
    """Compute union BoundingBox and tight oriented 4-corner polygon across WordBoxes."""
    x1 = min(w.box.x for w in words)
    y1 = min(w.box.y for w in words)
    x2 = max(w.box.x2 for w in words)
    y2 = max(w.box.y2 for w in words)
    union_box = BoundingBox(x=x1, y=y1, width=x2 - x1, height=y2 - y1)

    if len(words) == 1:
        return (union_box, words[0].polygon)

    polys = [w.polygon for w in words]
    if any(p is None or len(p) < 2 for p in polys):
        return (union_box, None)

    first_poly = polys[0]
    last_poly = polys[-1]
    assert first_poly is not None and last_poly is not None

    dx = float(last_poly[1][0] - first_poly[0][0])
    dy = float(last_poly[1][1] - first_poly[0][1])
    norm = math.hypot(dx, dy)
    if norm <= 1e-6:
        dx = float(first_poly[1][0] - first_poly[0][0])
        dy = float(first_poly[1][1] - first_poly[0][1])
        norm = math.hypot(dx, dy)
    if norm <= 1e-6:
        return (union_box, None)

    ux, uy = dx / norm, dy / norm
    vx, vy = -uy, ux

    all_pts = [pt for poly in polys if poly is not None for pt in poly]
    us = [pt[0] * ux + pt[1] * uy for pt in all_pts]
    vs = [pt[0] * vx + pt[1] * vy for pt in all_pts]
    u_min, u_max = min(us), max(us)
    v_min, v_max = min(vs), max(vs)

    corners = (
        (max(0, round(u_min * ux + v_min * vx)), max(0, round(u_min * uy + v_min * vy))),
        (max(0, round(u_max * ux + v_min * vx)), max(0, round(u_max * uy + v_min * vy))),
        (max(0, round(u_max * ux + v_max * vx)), max(0, round(u_max * uy + v_max * vy))),
        (max(0, round(u_min * ux + v_max * vx)), max(0, round(u_min * uy + v_max * vy))),
    )
    return (union_box, corners)
