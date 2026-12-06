"""Shared geometry helpers for PII and credential detectors."""

from __future__ import annotations

import math
from collections.abc import Sequence

from pii_redactor.models import BoundingBox, Polygon, WordBox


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
