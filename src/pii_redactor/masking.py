"""Irreversible pixel masking (solid black polygons/boxes) and face anonymization."""

from __future__ import annotations

import math
from collections.abc import Sequence

import cv2
import numpy as np
from numpy.typing import NDArray

from pii_redactor.models import BoundingBox, Detection, DetectionType, Polygon
from pii_redactor.prep import PreparedImage


def _pad_polygon(
    polygon: Polygon,
    padding: int,
    img_w: int,
    img_h: int,
) -> Polygon:
    """Expand a polygon outward by `padding` pixels along its local basis and clamp."""
    if padding <= 0 or len(polygon) < 3:
        return tuple(
            (max(0, min(img_w, pt[0])), max(0, min(img_h, pt[1]))) for pt in polygon
        )

    if len(polygon) >= 2:
        dx = float(polygon[1][0] - polygon[0][0])
        dy = float(polygon[1][1] - polygon[0][1])
        norm = math.hypot(dx, dy)
    else:
        norm = 0.0

    if norm <= 1e-6:
        # Degenerate edge fallback: expand radially away from centroid.
        cx = sum(pt[0] for pt in polygon) / len(polygon)
        cy = sum(pt[1] for pt in polygon) / len(polygon)
        expanded: list[tuple[int, int]] = []
        for px, py in polygon:
            rx, ry = px - cx, py - cy
            rnorm = math.hypot(rx, ry)
            if rnorm > 1e-6:
                nx = round(px + (rx / rnorm) * padding)
                ny = round(py + (ry / rnorm) * padding)
            else:
                nx, ny = px, py
            expanded.append((max(0, min(img_w, nx)), max(0, min(img_h, ny))))
        return tuple(expanded)

    ux, uy = dx / norm, dy / norm
    vx, vy = -uy, ux

    us = [pt[0] * ux + pt[1] * uy for pt in polygon]
    vs = [pt[0] * vx + pt[1] * vy for pt in polygon]
    u_min, u_max = min(us) - padding, max(us) + padding
    v_min, v_max = min(vs) - padding, max(vs) + padding

    corners = (
        (round(u_min * ux + v_min * vx), round(u_min * uy + v_min * vy)),
        (round(u_max * ux + v_min * vx), round(u_max * uy + v_min * vy)),
        (round(u_max * ux + v_max * vx), round(u_max * uy + v_max * vy)),
        (round(u_min * ux + v_max * vx), round(u_min * uy + v_max * vy)),
    )
    return tuple((max(0, min(img_w, x)), max(0, min(img_h, y))) for x, y in corners)


def _apply_face_anonymization(
    canvas: NDArray[np.uint8],
    detection: Detection,
    *,
    padding_ratio: float,
    pixel_blocks: int,
) -> None:
    """Apply irreversible pixelation + heavy Gaussian blur to a detected face region."""
    img_h, img_w = canvas.shape[:2]
    pad_px = max(4, round(max(detection.box.width, detection.box.height) * padding_ratio))
    padded_box = detection.box.pad(pad_px, img_w, img_h)
    if padded_box is None:
        return

    if detection.polygon is not None and len(detection.polygon) >= 3:
        padded_poly = _pad_polygon(detection.polygon, pad_px, img_w, img_h)
        poly_box = BoundingBox.from_polygon(padded_poly, img_w, img_h)
        if poly_box is not None:
            padded_box = poly_box
    else:
        padded_poly = None

    roi = canvas[padded_box.y : padded_box.y2, padded_box.x : padded_box.x2]
    roi_h, roi_w = roi.shape[:2]
    if roi_h <= 1 or roi_w <= 1:
        return

    blocks_w = max(2, min(pixel_blocks, roi_w))
    blocks_h = max(2, min(pixel_blocks, roi_h))
    tiny = cv2.resize(roi, (blocks_w, blocks_h), interpolation=cv2.INTER_AREA)
    pixelated = cv2.resize(tiny, (roi_w, roi_h), interpolation=cv2.INTER_NEAREST)

    k_dim = max(15, (min(roi_w, roi_h) // 2) | 1)
    blurred = cv2.GaussianBlur(pixelated, (k_dim, k_dim), sigmaX=0)

    if padded_poly is not None:
        local_mask = np.zeros((roi_h, roi_w), dtype=np.uint8)
        local_pts = np.array(
            [(px - padded_box.x, py - padded_box.y) for px, py in padded_poly],
            dtype=np.int32,
        )
        cv2.fillPoly(local_mask, [local_pts], 255)
        roi[local_mask > 0] = blurred[local_mask > 0]
    else:
        canvas[padded_box.y : padded_box.y2, padded_box.x : padded_box.x2] = blurred


def apply_redactions(
    prepared: PreparedImage,
    detections: Sequence[Detection],
    *,
    text_padding_px: int | None = None,
    face_padding_ratio: float = 0.12,
    face_pixel_blocks: int = 6,
) -> NDArray[np.uint8]:
    """Return a copy of original_rgb with black text/QR masks and blurred faces."""
    canvas: NDArray[np.uint8] = prepared.original_rgb.copy()
    img_h, img_w = canvas.shape[:2]

    for det in detections:
        if det.category == DetectionType.FACE:
            _apply_face_anonymization(
                canvas,
                det,
                padding_ratio=face_padding_ratio,
                pixel_blocks=face_pixel_blocks,
            )
            continue

        pad_px = (
            text_padding_px
            if text_padding_px is not None
            else min(16, max(4, round(0.15 * min(det.box.width, det.box.height))))
        )

        if det.polygon is not None and len(det.polygon) >= 3:
            padded_poly = _pad_polygon(det.polygon, pad_px, img_w, img_h)
            pts = np.array(padded_poly, dtype=np.int32)
            cv2.fillPoly(canvas, [pts], (0, 0, 0))
        else:
            padded_box = det.box.pad(pad_px, img_w, img_h)
            if padded_box is not None:
                cv2.rectangle(
                    canvas,
                    (padded_box.x, padded_box.y),
                    (max(padded_box.x, padded_box.x2 - 1), max(padded_box.y, padded_box.y2 - 1)),
                    (0, 0, 0),
                    thickness=-1,
                )

    return canvas
