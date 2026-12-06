"""Local multi-QR code detector using OpenCV QRCodeDetector (catches UPI/Aadhaar/2FA QRs)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from pii_redactor.models import BoundingBox, Detection, DetectionType
from pii_redactor.ocr.base import box_iou
from pii_redactor.prep import PreparedImage


def _extract_qr_quads(
    image: NDArray[np.uint8],
    qr_detector: Any,
    orig_w: int,
    orig_h: int,
) -> list[Detection]:
    ok, points = qr_detector.detectMulti(image)
    if not ok or points is None:
        return []

    detections: list[Detection] = []
    for quad in points:
        if len(quad) < 4:
            continue
        clamped_poly = tuple(
            (max(0, min(orig_w, round(float(pt[0])))), max(0, min(orig_h, round(float(pt[1])))))
            for pt in quad[:4]
        )
        box = BoundingBox.from_polygon(clamped_poly, orig_w, orig_h)
        if box is None:
            continue
        detections.append(
            Detection(
                category=DetectionType.QR_CODE,
                method="opencv_qr",
                box=box,
                confidence=0.98,
                polygon=clamped_poly,
            )
        )
    return detections


def _dedup_qr(detections: Sequence[Detection], iou_threshold: float = 0.5) -> list[Detection]:
    kept: list[Detection] = []
    for cand in detections:
        if any(box_iou(cand.box, ex.box) >= iou_threshold for ex in kept):
            continue
        kept.append(cand)
    return kept


def detect_qr_codes(
    prepared: PreparedImage,
    *,
    detector: Any | None = None,
    check_dark_inverted: bool = True,
) -> list[Detection]:
    """Detect all QR codes (including dark-mode inverted & tilted QRs) in original coordinates."""
    qr_det = detector if detector is not None else cv2.QRCodeDetector()
    gray = np.asarray(cv2.cvtColor(prepared.original_rgb, cv2.COLOR_RGB2GRAY), dtype=np.uint8)
    found = _extract_qr_quads(gray, qr_det, prepared.orig_width, prepared.orig_height)

    if check_dark_inverted and prepared.is_dark_mode:
        inverted = np.asarray(cv2.bitwise_not(gray), dtype=np.uint8)
        found.extend(_extract_qr_quads(inverted, qr_det, prepared.orig_width, prepared.orig_height))

    return _dedup_qr(found)
