"""Irreversible pixel masking (placeholder badges, solid black boxes) and face anonymization."""

from __future__ import annotations

import math
from collections.abc import Sequence
from enum import StrEnum

import cv2
import numpy as np
from numpy.typing import NDArray

from pii_redactor.models import BoundingBox, Detection, DetectionType, Polygon
from pii_redactor.prep import PreparedImage

_PLACEHOLDER_FILL: tuple[int, int, int] = (24, 28, 36)
_PLACEHOLDER_BORDER: tuple[int, int, int] = (71, 85, 105)
_PLACEHOLDER_TEXT: tuple[int, int, int] = (226, 232, 240)

_SHORT_TAG_ALIASES: dict[str, str] = {
    "AADHAAR": "ID",
    "API_KEY": "KEY",
    "ADDRESS": "ADDR",
    "CREDIT_CARD": "CARD",
    "DRIVING_LICENSE": "DL",
    "PASSPORT": "PASS",
    "PASSWORD": "PWD",
    "PERSON": "NAME",
    "QR_CODE": "QR",
    "SIGNATURE": "SIGN",
}


class RedactionStyle(StrEnum):
    """Visual replacement style applied to redacted text and QR regions."""

    PLACEHOLDER = "placeholder"
    BLACK_BOX = "black"


def _resolve_badge_label(
    category: DetectionType,
    box_w: int,
    box_h: int,
) -> tuple[str, float, int, int, int] | None:
    """Choose a legible `<TAG>` string and font geometry fitting inside `(box_w, box_h)`."""
    if box_w < 18 or box_h < 12:
        return None

    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 2 if box_h >= 48 and box_w >= 140 else 1
    max_w = max(8, box_w - 6)
    max_h = max(8, box_h - 4)
    target_h = max(8.0, (box_h - 6) * 0.60)
    base_scale = min(0.85, max(0.28, target_h / 22.0))

    raw_val = category.value
    short_val = _SHORT_TAG_ALIASES.get(raw_val, raw_val[:4])
    candidates = [f"<{raw_val}>"]
    if short_val != raw_val:
        candidates.append(f"<{short_val}>")

    for label in candidates:
        scale = base_scale
        (tw, th), _ = cv2.getTextSize(label, font, scale, thickness)
        if tw > max_w or th > max_h:
            fit_ratio = min(max_w / max(1, tw), max_h / max(1, th)) * 0.94
            scale *= fit_ratio
        if scale < 0.24:
            continue
        (tw, th), _ = cv2.getTextSize(label, font, scale, thickness)
        if tw <= max_w and th <= max_h:
            return (label, scale, thickness, tw, th)

    return None


def _draw_centered_badge_text(
    roi: NDArray[np.uint8],
    category: DetectionType,
) -> None:
    """Render crisp centered `<TAG>` text directly inside an already-wiped ROI buffer."""
    roi_h, roi_w = roi.shape[:2]
    fitted = _resolve_badge_label(category, roi_w, roi_h)
    if fitted is None:
        return
    label, scale, thickness, tw, th = fitted
    tx = max(2, (roi_w - tw) // 2)
    ty = min(roi_h - 2, max(th + 1, (roi_h + th) // 2))
    cv2.putText(
        roi,
        label,
        (tx, ty),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        _PLACEHOLDER_TEXT,
        thickness,
        lineType=cv2.LINE_AA,
    )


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


def _apply_placeholder_badge(
    canvas: NDArray[np.uint8],
    det: Detection,
    *,
    pad_px: int,
    img_w: int,
    img_h: int,
) -> None:
    """Irreversibly overwrite detection pixels with deep slate and render a `<TAG>` badge."""
    if det.polygon is not None and len(det.polygon) >= 3:
        padded_poly = _pad_polygon(det.polygon, pad_px, img_w, img_h)
        pts = np.array(padded_poly, dtype=np.int32)
        # Wipe 100% of underlying polygon pixels irreversibly first.
        cv2.fillPoly(canvas, [pts], _PLACEHOLDER_FILL)

        poly_box = BoundingBox.from_polygon(padded_poly, img_w, img_h)
        if poly_box is not None and poly_box.width >= 18 and poly_box.height >= 12:
            local_mask = np.zeros((poly_box.height, poly_box.width), dtype=np.uint8)
            local_pts = np.array(
                [(px - poly_box.x, py - poly_box.y) for px, py in padded_poly],
                dtype=np.int32,
            )
            cv2.fillPoly(local_mask, [local_pts], 255)
            roi = canvas[poly_box.y : poly_box.y2, poly_box.x : poly_box.x2]

            dx = float(padded_poly[1][0] - padded_poly[0][0])
            dy = float(padded_poly[1][1] - padded_poly[0][1])
            norm = math.hypot(dx, dy)
            use_upright = det.category == DetectionType.QR_CODE or norm <= 1e-6

            if not use_upright:
                ux, uy = dx / norm, dy / norm
                vx, vy = -uy, ux
                us = [pt[0] * ux + pt[1] * uy for pt in padded_poly]
                vs = [pt[0] * vx + pt[1] * vy for pt in padded_poly]
                if (max(vs) - min(vs)) > (max(us) - min(us)) * 1.2:
                    ux, uy, vx, vy = vx, vy, -ux, -uy
                if ux < -1e-6 or (abs(ux) <= 1e-6 and uy < 0.0):
                    ux, uy, vx, vy = -ux, -uy, -vx, -vy

                if abs(uy) < 0.06:
                    use_upright = True
                else:
                    us = [pt[0] * ux + pt[1] * uy for pt in padded_poly]
                    vs = [pt[0] * vx + pt[1] * vy for pt in padded_poly]
                    u_min, u_max = min(us), max(us)
                    v_min, v_max = min(vs), max(vs)
                    u_len = round(u_max - u_min)
                    v_len = round(v_max - v_min)
                    if u_len >= 18 and v_len >= 12 and u_len <= img_w * 2 and v_len <= img_h * 2:
                        badge = np.full((v_len, u_len, 3), _PLACEHOLDER_FILL, dtype=np.uint8)
                        _draw_centered_badge_text(badge, det.category)
                        warp_mat = np.array(
                            [
                                [ux, vx, u_min * ux + v_min * vx - poly_box.x],
                                [uy, vy, u_min * uy + v_min * vy - poly_box.y],
                            ],
                            dtype=np.float64,
                        )
                        warped = cv2.warpAffine(
                            badge,
                            warp_mat,
                            (poly_box.width, poly_box.height),
                            flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT,
                            borderValue=_PLACEHOLDER_FILL,
                        )
                        roi[local_mask > 0] = warped[local_mask > 0]

            if use_upright:
                badge = np.full(
                    (poly_box.height, poly_box.width, 3), _PLACEHOLDER_FILL, dtype=np.uint8
                )
                _draw_centered_badge_text(badge, det.category)
                roi[local_mask > 0] = badge[local_mask > 0]

        cv2.polylines(
            canvas,
            [pts],
            isClosed=True,
            color=_PLACEHOLDER_BORDER,
            thickness=1,
            lineType=cv2.LINE_AA,
        )
        return

    padded_box = det.box.pad(pad_px, img_w, img_h)
    if padded_box is None:
        return

    x1, y1 = padded_box.x, padded_box.y
    x2, y2 = max(x1, padded_box.x2 - 1), max(y1, padded_box.y2 - 1)
    cv2.rectangle(canvas, (x1, y1), (x2, y2), _PLACEHOLDER_FILL, thickness=-1)
    roi = canvas[padded_box.y : padded_box.y2, padded_box.x : padded_box.x2]
    _draw_centered_badge_text(roi, det.category)
    if padded_box.width >= 6 and padded_box.height >= 6:
        cv2.rectangle(canvas, (x1, y1), (x2, y2), _PLACEHOLDER_BORDER, thickness=1)


def apply_redactions(
    prepared: PreparedImage,
    detections: Sequence[Detection],
    *,
    style: RedactionStyle | str = RedactionStyle.PLACEHOLDER,
    text_padding_px: int | None = None,
    face_padding_ratio: float = 0.12,
    face_pixel_blocks: int = 6,
) -> NDArray[np.uint8]:
    """Return a copy of original_rgb with redacted text/QR regions and blurred faces."""
    resolved_style = RedactionStyle(style)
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

        if resolved_style == RedactionStyle.PLACEHOLDER:
            _apply_placeholder_badge(
                canvas,
                det,
                pad_px=pad_px,
                img_w=img_w,
                img_h=img_h,
            )
            continue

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
