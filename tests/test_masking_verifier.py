"""Tests for pixel masking (black polygons, face pixelate+blur) and Zero-Leak Verification."""

from __future__ import annotations

import math

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFont

from pii_redactor.detectors import (
    detect_label_neighbors,
    detect_qr_codes,
    detect_rule_pii,
    verhoeff_compute_check_digit,
)
from pii_redactor.masking import apply_redactions
from pii_redactor.models import BoundingBox, Detection, DetectionType
from pii_redactor.ocr import RapidOCRBackend, build_lines
from pii_redactor.prep import load_and_prepare
from pii_redactor.verifier import verify_zero_leak


def test_apply_redactions_is_immutable_and_masks_tilted_polygons_tightly_l_mv1_l_mv4() -> None:
    arr = np.full((300, 300, 3), 245, dtype=np.uint8)
    before_copy = arr.copy()
    prepared = load_and_prepare(arr, upscale_min_width=0, upscale_min_dim=0)

    # -45 degree tilted thin strip centered at (150, 150)
    rad = math.radians(-45.0)
    ux, uy = math.cos(rad), math.sin(rad)
    vx, vy = -uy, ux
    hw, hh = 70.0, 10.0
    poly = (
        (round(150 - hw * ux - hh * vx), round(150 - hw * uy - hh * vy)),
        (round(150 + hw * ux - hh * vx), round(150 + hw * uy - hh * vy)),
        (round(150 + hw * ux + hh * vx), round(150 + hw * uy + hh * vy)),
        (round(150 - hw * ux + hh * vx), round(150 - hw * uy + hh * vy)),
    )
    box = BoundingBox.from_polygon(poly, 300, 300)
    assert box is not None
    det = Detection(
        category=DetectionType.AADHAAR,
        method="verhoeff",
        box=box,
        confidence=0.99,
        polygon=poly,
    )

    sanitized = apply_redactions(prepared, [det], text_padding_px=4)

    # L-MV4: original buffer must remain untouched.
    assert np.array_equal(prepared.original_rgb, before_copy)
    # Center of tilted strip is solid black (0, 0, 0).
    assert tuple(int(c) for c in sanitized[150, 150]) == (0, 0, 0)
    # Top-left corner of axis-aligned box (far from the -45 deg diagonal) remains background!
    assert tuple(int(c) for c in sanitized[box.y, box.x]) == (245, 245, 245)


def test_face_anonymization_pixelates_and_blurs_irreversibly_l_mv2() -> None:
    arr = np.full((240, 240, 3), 240, dtype=np.uint8)
    # High-frequency checkerboard pattern inside face box [60..140, 60..140].
    for y in range(60, 140, 4):
        for x in range(60, 140, 4):
            val = 230 if ((x // 4 + y // 4) % 2 == 0) else 30
            arr[y : y + 4, x : x + 4] = (val, val, val)

    orig_roi_std = float(np.std(arr[60:140, 60:140]))
    prepared = load_and_prepare(arr, upscale_min_width=0, upscale_min_dim=0)
    face_det = Detection(
        category=DetectionType.FACE,
        method="blazeface",
        box=BoundingBox(x=60, y=60, width=80, height=80),
        confidence=0.96,
    )

    sanitized = apply_redactions(prepared, [face_det])
    blurred_roi = sanitized[60:140, 60:140]
    # Heavy smoothing destroys high-frequency details without turning the face solid black.
    assert float(np.std(blurred_roi)) < orig_roi_std * 0.25
    assert float(np.mean(blurred_roi)) > 40.0


def _make_qr_rgb(payload: str) -> NDArray[np.uint8]:
    enc = cv2.QRCodeEncoder.create()
    raw = np.asarray(enc.encode(payload), dtype=np.uint8)
    big = cv2.resize(raw, (raw.shape[1] * 5, raw.shape[0] * 5), interpolation=cv2.INTER_NEAREST)
    bordered = cv2.copyMakeBorder(big, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
    return np.asarray(cv2.cvtColor(bordered, cv2.COLOR_GRAY2RGB), dtype=np.uint8)


def test_zero_leak_verifier_fails_on_unredacted_and_passes_after_masking_l_mv3() -> None:
    aadhaar = "23415678901" + verhoeff_compute_check_digit("23415678901")
    spaced_aadhaar = f"{aadhaar[:4]} {aadhaar[4:8]} {aadhaar[8:]}"

    img = Image.new("RGB", (760, 320), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=26)
    draw.text((30, 30), f"Aadhaar: {spaced_aadhaar}", fill=(10, 10, 10), font=font)
    draw.text((30, 95), "Password: DemoSecret99", fill=(10, 10, 10), font=font)
    draw.text((30, 165), "Status: Active", fill=(10, 10, 10), font=font)

    canvas = np.asarray(img, dtype=np.uint8).copy()
    qr_patch = _make_qr_rgb("upi://pay?pa=test@bank")
    qh, qw = qr_patch.shape[:2]
    canvas[30 : 30 + qh, 540 : 540 + qw] = qr_patch

    ocr_backend = RapidOCRBackend()

    # 1. Unredacted screenshot MUST fail Zero-Leak Verification.
    unredacted_check = verify_zero_leak(canvas, ocr_backend)
    assert unredacted_check.passed is False
    assert unredacted_check.residual_count >= 3

    # 2. Detect and mask all sensitive regions.
    prepared = load_and_prepare(canvas)
    words = ocr_backend.extract_words(prepared)
    lines = build_lines(words)
    detections = [
        *detect_rule_pii(lines),
        *detect_label_neighbors(lines),
        *detect_qr_codes(prepared),
    ]
    sanitized = apply_redactions(prepared, detections)

    # 3. Sanitized screenshot MUST pass Zero-Leak Verification while non-PII remains readable.
    clean_check = verify_zero_leak(sanitized, ocr_backend)
    assert clean_check.passed is True
    assert clean_check.residual_count == 0

    post_words = ocr_backend.extract_words(load_and_prepare(sanitized))
    post_text = " ".join(w.text for w in post_words)
    assert "Active" in post_text
    assert "DemoSecret99" not in post_text
