"""Tests for pixel masking (black polygons, face pixelate+blur) and Zero-Leak Verification."""

from __future__ import annotations

import math
import time
from collections.abc import Sequence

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
from pii_redactor.masking import RedactionStyle, apply_redactions
from pii_redactor.models import BoundingBox, Detection, DetectionType, TextLine, WordBox
from pii_redactor.ocr import OCRBackend, RapidOCRBackend, build_lines
from pii_redactor.prep import PreparedImage, load_and_prepare
from pii_redactor.verifier import verify_cropped_regions, verify_zero_leak


def test_apply_redactions_is_immutable_and_masks_tilted_polygons_tightly_l_mv1_l_mv4() -> None:
    arr = np.full((300, 300, 3), 245, dtype=np.uint8)
    # -45 degree tilted thin strip centered at (150, 150)
    rad = math.radians(-45.0)
    ux, uy = math.cos(rad), math.sin(rad)
    vx, vy = -uy, ux
    hw, hh = 70.0, 12.0
    # Paint bright red text-like stroke strictly along the -45 deg centerline inside the strip.
    cv2.line(
        arr,
        (round(150 - 55 * ux), round(150 - 55 * uy)),
        (round(150 + 55 * ux), round(150 + 55 * uy)),
        (220, 20, 20),
        thickness=4,
    )
    before_copy = arr.copy()
    prepared = load_and_prepare(arr, upscale_min_width=0, upscale_min_dim=0)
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

    black_out = apply_redactions(
        prepared, [det], style=RedactionStyle.BLACK_BOX, text_padding_px=4
    )
    placeholder_out = apply_redactions(prepared, [det], text_padding_px=4)

    # L-MV4: original buffer must remain untouched.
    assert np.array_equal(prepared.original_rgb, before_copy)
    # BLACK_BOX: center of tilted strip is solid black (0, 0, 0) and outer corner untouched.
    assert tuple(int(c) for c in black_out[150, 150]) == (0, 0, 0)
    assert tuple(int(c) for c in black_out[box.y, box.x]) == (245, 245, 245)

    # PLACEHOLDER (default): underlying red stroke is completely wiped and corner stays clean.
    assert tuple(int(c) for c in placeholder_out[box.y, box.x]) == (245, 245, 245)
    # No red stroke pixels (R > G + 40) survive anywhere inside the image.
    red_diff = placeholder_out[:, :, 0].astype(np.int16) - placeholder_out[:, :, 1].astype(np.int16)
    assert int(np.max(red_diff)) < 10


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

    # 2. Detect and mask all sensitive regions with default PLACEHOLDER and BLACK_BOX.
    prepared = load_and_prepare(canvas)
    words = ocr_backend.extract_words(prepared)
    lines = build_lines(words)
    detections = [
        *detect_rule_pii(lines),
        *detect_label_neighbors(lines),
        *detect_qr_codes(prepared),
    ]
    placeholder_img = apply_redactions(prepared, detections)
    black_img = apply_redactions(prepared, detections, style=RedactionStyle.BLACK_BOX)

    # 3. Both styles MUST pass fast & strict Zero-Leak Verification without <TAG> loops.
    for sanitized in (placeholder_img, black_img):
        fast_check = verify_cropped_regions(sanitized, ocr_backend, detections)
        assert fast_check.passed is True
        assert fast_check.residual_count == 0

        strict_check = verify_zero_leak(
            sanitized, ocr_backend, regions=detections, strict_full_verify=True
        )
        assert strict_check.passed is True
        assert strict_check.residual_count == 0

        post_words = ocr_backend.extract_words(load_and_prepare(sanitized))
        post_text = " ".join(w.text for w in post_words)
        assert "Active" in post_text
        assert "DemoSecret99" not in post_text


def test_placeholder_wipes_bright_digits_and_suppresses_tag_false_positives() -> None:
    img = Image.new("RGB", (640, 180), (22, 26, 34))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=24)
    draw.text((24, 30), "Password:", fill=(220, 225, 235), font=font)
    draw.text((160, 30), "SuperSecret42", fill=(40, 240, 80), font=font)
    arr = np.asarray(img, dtype=np.uint8)
    prepared = load_and_prepare(arr)

    det = Detection(
        category=DetectionType.PASSWORD,
        method="label_neighbor",
        box=BoundingBox(x=156, y=26, width=185, height=34),
        confidence=0.96,
    )
    sanitized = apply_redactions(prepared, [det], style=RedactionStyle.PLACEHOLDER)

    # Green secret glyphs (G - R > 40) must be 100% wiped inside the masked region.
    roi = sanitized[22:64, 152:346]
    green_excess = roi[:, :, 1].astype(np.int16) - roi[:, :, 0].astype(np.int16)
    assert int(np.max(green_excess)) < 15

    # Even if an OCR/NER combo reads "<PASSWORD>" next to "Password:", verifier must pass.
    class _BadgeOCR(OCRBackend):
        @property
        def name(self) -> str:
            return "fake_ocr"

        def extract_words(self, prepared_img: PreparedImage) -> list[WordBox]:
            del prepared_img
            return [
                WordBox(
                    text="Password:",
                    box=BoundingBox(x=24, y=30, width=110, height=24),
                    confidence=0.99,
                ),
                WordBox(
                    text="<PASSWORD>",
                    box=BoundingBox(x=156, y=26, width=185, height=34),
                    confidence=0.99,
                ),
            ]

    class _OvereagerNER:
        @property
        def name(self) -> str:
            return "fake_ner"

        def detect(self, prepared_img: PreparedImage, lines: Sequence[TextLine]) -> list[Detection]:
            del prepared_img, lines
            return [
                Detection(
                    category=DetectionType.PASSWORD,
                    method="layoutlmv3_onnx",
                    box=BoundingBox(x=156, y=26, width=185, height=34),
                    confidence=0.95,
                )
            ]

    res = verify_zero_leak(
        sanitized,
        _BadgeOCR(),
        ner_backend=_OvereagerNER(),
        regions=[det],
        strict_full_verify=True,
    )
    assert res.passed is True
    assert res.residual_count == 0


def test_fast_verify_uses_single_grayscale_crop_and_cuts_latency() -> None:
    img = Image.new("RGB", (920, 560), (22, 26, 34))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=22)
    draw.text((40, 60), "API_KEY=", fill=(220, 225, 235), font=font)
    draw.text((150, 60), "sk_live_DemoKey987654321", fill=(235, 240, 245), font=font)
    draw.text((40, 120), "Environment: staging", fill=(180, 190, 200), font=font)
    arr = np.asarray(img, dtype=np.uint8)
    prepared = load_and_prepare(arr)

    det = Detection(
        category=DetectionType.API_KEY,
        method="api_key_prefix",
        box=BoundingBox(x=148, y=56, width=320, height=32),
        confidence=0.99,
    )
    sanitized = apply_redactions(prepared, [det], style=RedactionStyle.PLACEHOLDER)

    class _CountingOCR(OCRBackend):
        def __init__(self, inner: RapidOCRBackend) -> None:
            self._inner = inner
            self.calls: list[tuple[int, int, bool]] = []

        @property
        def name(self) -> str:
            return self._inner.name

        def extract_words(self, prepared_img: PreparedImage) -> list[WordBox]:
            self.calls.append(
                (
                    prepared_img.orig_width,
                    prepared_img.orig_height,
                    prepared_img.dark_variant_rgb is not None,
                )
            )
            return self._inner.extract_words(prepared_img)

    class _CountingNER:
        def __init__(self) -> None:
            self.calls = 0

        @property
        def name(self) -> str:
            return "counting_ner"

        def detect(self, prepared_img: PreparedImage, lines: Sequence[TextLine]) -> list[Detection]:
            del prepared_img, lines
            self.calls += 1
            return []

    real_ocr = RapidOCRBackend()
    # Warm up ONNX session before timing comparison.
    real_ocr.extract_words(load_and_prepare(sanitized))

    counting_ocr = _CountingOCR(real_ocr)
    counting_ner = _CountingNER()

    t0 = time.perf_counter()
    fast_res = verify_zero_leak(
        sanitized,
        counting_ocr,
        ner_backend=counting_ner,
        regions=[det],
        fast_verify=True,
    )
    fast_ms = (time.perf_counter() - t0) * 1000.0

    assert fast_res.passed is True
    assert counting_ner.calls == 0
    assert len(counting_ocr.calls) == 1
    crop_w, crop_h, has_dark = counting_ocr.calls[0]
    assert crop_w < 920 and crop_h < 560
    assert has_dark is False

    counting_ocr.calls.clear()
    t1 = time.perf_counter()
    strict_res = verify_zero_leak(
        sanitized,
        counting_ocr,
        ner_backend=counting_ner,
        regions=[det],
        strict_full_verify=True,
    )
    strict_ms = (time.perf_counter() - t1) * 1000.0

    assert strict_res.passed is True
    assert counting_ner.calls == 1
    assert counting_ocr.calls[0] == (920, 560, True)
    assert fast_ms < strict_ms
