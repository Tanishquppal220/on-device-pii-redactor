"""Zero-Leak Verification re-scan confirming no detected secrets remain readable."""

from __future__ import annotations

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
from pii_redactor.models import Detection
from pii_redactor.ocr import OCRBackend, build_lines, estimate_dominant_angle
from pii_redactor.prep import load_and_prepare


class VerificationResult(BaseModel):
    """Secret-free result of re-scanning a sanitized image for residual leaks."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    passed: bool
    residual_count: int = Field(ge=0)
    residual_detections: tuple[Detection, ...] = ()


def verify_zero_leak(
    sanitized_rgb: NDArray[np.uint8],
    ocr_backend: OCRBackend,
    *,
    face_backend: FaceBackend | None = None,
    ner_backend: NERBackend | None = None,
    check_qr: bool = True,
) -> VerificationResult:
    """Re-run local OCR, rules, neighbor, QR, and optional AI detectors on output pixels."""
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

    return VerificationResult(
        passed=len(residuals) == 0,
        residual_count=len(residuals),
        residual_detections=tuple(residuals),
    )
