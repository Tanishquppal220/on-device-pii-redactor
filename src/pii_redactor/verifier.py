"""Zero-Leak Verification re-scan confirming no detected secrets remain readable."""

from __future__ import annotations

import re
from collections.abc import Sequence

import cv2
import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from pii_redactor.detectors import (
    FaceBackend,
    NERBackend,
    detect_label_neighbors,
    detect_qr_codes,
    detect_rule_pii,
)
from pii_redactor.models import BoundingBox, Detection, DetectionType, Polygon, WordBox
from pii_redactor.ocr import OCRBackend, build_lines, estimate_dominant_angle
from pii_redactor.ocr.base import box_containment, box_iou
from pii_redactor.prep import DARK_MODE_LUMA_THRESHOLD, PreparedImage, load_and_prepare

_KNOWN_TAG_NAMES: frozenset[str] = frozenset(
    {
        *(cat.value for cat in DetectionType),
        "SECRET",
        "ID",
        "KEY",
        "ADDR",
        "CARD",
        "DL",
        "PASS",
        "PWD",
        "NAME",
        "QR",
        "SIGN",
    }
)
_BRACKETED_TAG_RE = re.compile(r"^[<\[\(«]\s*([A-Za-z][A-Za-z0-9_\- ]{1,24})\s*[>\]\)»]$")
_HALF_BRACKET_TAG_RE = re.compile(
    r"^(?:[<\[\(«]\s*([A-Za-z][A-Za-z0-9_\-]{1,24})|([A-Za-z][A-Za-z0-9_\-]{1,24})\s*[>\]\)»])$"
)


class VerificationResult(BaseModel):
    """Secret-free result of re-scanning a sanitized image for residual leaks."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    passed: bool
    residual_count: int = Field(ge=0)
    residual_detections: tuple[Detection, ...] = ()


def _is_placeholder_badge_word(
    word: WordBox,
    redacted_regions: Sequence[Detection] | None = None,
) -> bool:
    """Return True when an OCR word is a `<CATEGORY>` placeholder badge drawn by masking."""
    stripped = word.text.strip()
    if not stripped:
        return False

    m_full = _BRACKETED_TAG_RE.match(stripped)
    if m_full is not None:
        inner = m_full.group(1).strip().upper().replace("-", "_").replace(" ", "_")
        if inner in _KNOWN_TAG_NAMES or (
            stripped.startswith("<")
            and stripped.endswith(">")
            and inner.replace("_", "").isalpha()
        ):
            return True

    m_half = _HALF_BRACKET_TAG_RE.match(stripped)
    if m_half is not None:
        inner = (m_half.group(1) or m_half.group(2) or "").strip().upper().replace("-", "_")
        if inner in _KNOWN_TAG_NAMES:
            return True

    if redacted_regions:
        bare = stripped.upper().strip("<>[]()«» ").replace("-", "_")
        if bare in _KNOWN_TAG_NAMES and any(
            box_containment(word.box, reg.box) >= 0.4 or box_iou(word.box, reg.box) >= 0.25
            for reg in redacted_regions
        ):
            return True

    return False


def _filter_placeholder_residuals(
    residuals: Sequence[Detection],
    words: Sequence[WordBox],
    redacted_regions: Sequence[Detection] | None = None,
) -> list[Detection]:
    """Suppress false-positive text/NER hits caused solely by `<TAG>` placeholder badges."""
    kept: list[Detection] = []
    for det in residuals:
        if det.category in (DetectionType.FACE, DetectionType.QR_CODE):
            kept.append(det)
            continue
        overlapping = [
            w
            for w in words
            if box_containment(w.box, det.box) >= 0.5 or box_iou(w.box, det.box) >= 0.3
        ]
        if overlapping and all(
            _is_placeholder_badge_word(w, redacted_regions) for w in overlapping
        ):
            continue
        kept.append(det)
    return kept


def _merge_crop_boxes(
    regions: Sequence[Detection],
    img_w: int,
    img_h: int,
    *,
    padding_px: int,
    merge_gap_px: int,
) -> list[BoundingBox]:
    """Pad regions and iteratively merge nearby/overlapping boxes into minimal crop ROIs."""
    boxes: list[BoundingBox] = []
    for det in regions:
        padded = det.box.pad(padding_px, img_w, img_h)
        if padded is not None:
            boxes.append(padded)

    changed = True
    while changed and len(boxes) > 1:
        changed = False
        merged: list[BoundingBox] = []
        used = [False] * len(boxes)
        for idx, box_a in enumerate(boxes):
            if used[idx]:
                continue
            cur = box_a
            used[idx] = True
            for jdx in range(idx + 1, len(boxes)):
                if used[jdx]:
                    continue
                box_b = boxes[jdx]
                if (
                    cur.x - merge_gap_px <= box_b.x2
                    and box_b.x - merge_gap_px <= cur.x2
                    and cur.y - merge_gap_px <= box_b.y2
                    and box_b.y - merge_gap_px <= cur.y2
                ):
                    nx1 = min(cur.x, box_b.x)
                    ny1 = min(cur.y, box_b.y)
                    nx2 = max(cur.x2, box_b.x2)
                    ny2 = max(cur.y2, box_b.y2)
                    cur = BoundingBox(x=nx1, y=ny1, width=nx2 - nx1, height=ny2 - ny1)
                    used[jdx] = True
                    changed = True
            merged.append(cur)
        boxes = merged
    return boxes


def _prepare_fast_crop(crop_rgb: NDArray[np.uint8], *, is_dark_mode: bool) -> PreparedImage:
    """Build a single-pass grayscale PreparedImage (no dual-pass dark fallback)."""
    orig_h, orig_w = crop_rgb.shape[:2]
    gray = np.asarray(cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY), dtype=np.uint8)
    if is_dark_mode:
        gray = np.asarray(255 - gray, dtype=np.uint8)
    gray_rgb = np.asarray(cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB), dtype=np.uint8)

    if orig_h < 64:
        scale = min(2.0, 96.0 / max(1, orig_h))
        ocr_w = max(orig_w, round(orig_w * scale))
        ocr_h = max(orig_h, round(orig_h * scale))
        ocr_rgb = np.asarray(
            cv2.resize(gray_rgb, (ocr_w, ocr_h), interpolation=cv2.INTER_CUBIC),
            dtype=np.uint8,
        )
    else:
        ocr_w, ocr_h = orig_w, orig_h
        ocr_rgb = gray_rgb

    return PreparedImage(
        original_rgb=crop_rgb,
        ocr_rgb=ocr_rgb,
        dark_variant_rgb=None,
        orig_width=orig_w,
        orig_height=orig_h,
        ocr_width=ocr_w,
        ocr_height=ocr_h,
        scale_x=ocr_w / orig_w,
        scale_y=ocr_h / orig_h,
        is_dark_mode=False,
    )


def _offset_polygon(polygon: Polygon | None, dx: int, dy: int) -> Polygon | None:
    if polygon is None:
        return None
    return tuple((px + dx, py + dy) for px, py in polygon)


def _offset_word(word: WordBox, dx: int, dy: int) -> WordBox:
    return WordBox(
        text=word.text,
        box=BoundingBox(
            x=word.box.x + dx,
            y=word.box.y + dy,
            width=word.box.width,
            height=word.box.height,
        ),
        confidence=word.confidence,
        polygon=_offset_polygon(word.polygon, dx, dy),
    )


def _offset_detection(det: Detection, dx: int, dy: int) -> Detection:
    return Detection(
        category=det.category,
        method=det.method,
        box=BoundingBox(
            x=det.box.x + dx,
            y=det.box.y + dy,
            width=det.box.width,
            height=det.box.height,
        ),
        confidence=det.confidence,
        polygon=_offset_polygon(det.polygon, dx, dy),
    )


def verify_cropped_regions(
    sanitized_rgb: NDArray[np.uint8],
    ocr_backend: OCRBackend,
    regions: Sequence[Detection],
    *,
    crop_padding_px: int = 40,
    merge_gap_px: int = 48,
    check_qr: bool = True,
) -> VerificationResult:
    """Fast cropped-region zero-leak check using single-pass grayscale OCR (no LayoutLMv3)."""
    if sanitized_rgb.ndim != 3 or sanitized_rgb.size == 0:
        raise ValueError("sanitized_rgb must be a non-empty 3D RGB array")
    if not regions:
        return VerificationResult(passed=True, residual_count=0, residual_detections=())

    img_h, img_w = sanitized_rgb.shape[:2]
    full_gray = cv2.cvtColor(sanitized_rgb, cv2.COLOR_RGB2GRAY)
    is_dark_mode = float(np.median(full_gray)) < DARK_MODE_LUMA_THRESHOLD

    text_regions = [det for det in regions if det.category != DetectionType.FACE]
    crop_boxes = _merge_crop_boxes(
        text_regions,
        img_w,
        img_h,
        padding_px=crop_padding_px,
        merge_gap_px=merge_gap_px,
    )

    all_words: list[WordBox] = []
    raw_residuals: list[Detection] = []
    for cbox in crop_boxes:
        crop_rgb = np.ascontiguousarray(sanitized_rgb[cbox.y : cbox.y2, cbox.x : cbox.x2])
        fast_prep = _prepare_fast_crop(crop_rgb, is_dark_mode=is_dark_mode)
        local_words = ocr_backend.extract_words(fast_prep)
        all_words.extend(_offset_word(w, cbox.x, cbox.y) for w in local_words)

    if all_words:
        lines = build_lines(all_words)
        raw_residuals.extend(detect_rule_pii(lines))
        raw_residuals.extend(detect_label_neighbors(lines))

    if check_qr:
        qr_regions = [det for det in regions if det.category == DetectionType.QR_CODE]
        qr_crops = _merge_crop_boxes(
            qr_regions,
            img_w,
            img_h,
            padding_px=max(16, crop_padding_px // 2),
            merge_gap_px=merge_gap_px,
        )
        for qbox in qr_crops:
            qr_rgb = np.ascontiguousarray(sanitized_rgb[qbox.y : qbox.y2, qbox.x : qbox.x2])
            qr_prep = load_and_prepare(qr_rgb, upscale_min_width=0, upscale_min_dim=0)
            for qr_det in detect_qr_codes(qr_prep):
                raw_residuals.append(_offset_detection(qr_det, qbox.x, qbox.y))

    filtered = _filter_placeholder_residuals(raw_residuals, all_words, redacted_regions=regions)
    return VerificationResult(
        passed=len(filtered) == 0,
        residual_count=len(filtered),
        residual_detections=tuple(filtered),
    )


def verify_zero_leak(
    sanitized_rgb: NDArray[np.uint8],
    ocr_backend: OCRBackend,
    *,
    face_backend: FaceBackend | None = None,
    ner_backend: NERBackend | None = None,
    check_qr: bool = True,
    regions: Sequence[Detection] | None = None,
    fast_verify: bool = True,
    strict_full_verify: bool = False,
) -> VerificationResult:
    """Re-scan sanitized output pixels for residual leaks (fast cropped or strict full)."""
    if not strict_full_verify and fast_verify and regions is not None:
        return verify_cropped_regions(
            sanitized_rgb,
            ocr_backend,
            regions,
            check_qr=check_qr,
        )

    prepared = load_and_prepare(sanitized_rgb)
    words = ocr_backend.extract_words(prepared)
    lines = build_lines(words)

    residuals: list[Detection] = []
    residuals.extend(detect_rule_pii(lines))
    residuals.extend(detect_label_neighbors(lines))

    if check_qr:
        residuals.extend(detect_qr_codes(prepared))

    if ner_backend is not None:
        residuals.extend(ner_backend.detect(prepared, lines))

    if face_backend is not None:
        angle_deg = estimate_dominant_angle(words)
        residuals.extend(face_backend.detect_faces(prepared, angle_deg=angle_deg))

    filtered = _filter_placeholder_residuals(residuals, words, redacted_regions=regions)
    return VerificationResult(
        passed=len(filtered) == 0,
        residual_count=len(filtered),
        residual_detections=tuple(filtered),
    )
