"""Tests for core data models and image preprocessor loophole protections."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from pydantic import ValidationError

from pii_redactor.models import (
    BoundingBox,
    CharSpan,
    Detection,
    DetectionType,
    RedactionAuditLog,
    TextLine,
    WordBox,
)
from pii_redactor.prep import ImagePrepError, load_and_prepare


def test_wordbox_and_textline_repr_redact_raw_secrets() -> None:
    secret_value = "SuperSecretPwd99!"
    box = BoundingBox(x=10, y=20, width=120, height=24)
    word = WordBox(text=secret_value, box=box, confidence=0.98)
    line = TextLine(
        text=secret_value,
        words=(word,),
        spans=(CharSpan(start=0, end=len(secret_value), word_index=0),),
        box=box,
    )

    assert secret_value not in repr(word)
    assert secret_value not in str(word)
    assert secret_value not in repr(line)
    assert secret_value not in str(line)
    assert f"len={len(secret_value)}" in repr(word)


def test_detection_and_audit_log_forbid_raw_secret_fields() -> None:
    box = BoundingBox(x=10, y=20, width=80, height=20)
    with pytest.raises(ValidationError):
        Detection(
            category=DetectionType.PASSWORD,
            method="label_neighbor",
            box=box,
            confidence=0.99,
            text="Secret123",  # type: ignore[call-arg]
        )

    det = Detection(
        category=DetectionType.AADHAAR,
        method="verhoeff",
        box=box,
        confidence=1.0,
    )
    audit = RedactionAuditLog(
        image_width=800,
        image_height=600,
        counts={DetectionType.AADHAAR: 1},
        detections=(det,),
        zero_leak_passed=True,
    )
    serialized = audit.model_dump_json()
    assert "AADHAAR" in serialized
    assert "verhoeff" in serialized


def test_bounding_box_conservative_unscaling_and_clamping() -> None:
    # Fractional OCR box in 2x scaled space: x=21..41 -> unscaled 10.5..20.5 -> floor 10, ceil 21
    mapped = BoundingBox.from_unscaled(
        x=21.0,
        y=39.0,
        width=20.0,
        height=18.0,
        scale_x=2.0,
        scale_y=2.0,
        image_width=100,
        image_height=100,
    )
    assert mapped == BoundingBox(x=10, y=19, width=11, height=10)

    # Out-of-bounds box clamps safely or returns None if entirely outside
    clipped = BoundingBox(x=90, y=90, width=30, height=20).clamp(100, 100)
    assert clipped == BoundingBox(x=90, y=90, width=10, height=10)
    assert BoundingBox(x=120, y=90, width=10, height=10).clamp(100, 100) is None


def test_bounding_box_normalized_1000() -> None:
    box = BoundingBox(x=250, y=100, width=500, height=200)
    assert box.to_normalized_1000(1000, 1000) == (250, 100, 750, 300)


def test_prep_applies_exif_transpose_and_rgba_white_composite(tmp_path: Path) -> None:
    # Create 40x20 image with EXIF Orientation=6 (90 deg CW rotation -> displayed as 20x40).
    rgba = Image.new("RGBA", (40, 20), (0, 0, 0, 0))
    # Draw an opaque red pixel at (0, 0) in raw memory; EXIF tag 6 moves it to top-right.
    rgba.putpixel((0, 0), (200, 10, 10, 255))
    rgb = Image.alpha_composite(Image.new("RGBA", rgba.size, (255, 255, 255, 255)), rgba).convert(
        "RGB"
    )
    exif = rgb.getexif()
    exif[274] = 6  # Orientation: Rotate 90 CW -> transposed size becomes (20, 40)

    img_path = tmp_path / "rotated.jpg"
    rgb.save(img_path, format="JPEG", exif=exif)

    prepared = load_and_prepare(img_path)
    assert (prepared.orig_width, prepared.orig_height) == (20, 40)

    # Also test transparent RGBA PNG bytes composited onto white (not black)
    png_buf = io.BytesIO()
    rgba.save(png_buf, format="PNG")
    png_prep = load_and_prepare(png_buf.getvalue())
    assert png_prep.original_rgb.shape == (20, 40, 3)
    # Transparent pixel at (10, 10) must be white (255, 255, 255), not black (0, 0, 0)
    assert tuple(int(c) for c in png_prep.original_rgb[10, 10]) == (255, 255, 255)


def test_prep_conditional_upscale_and_dark_mode_non_destructive() -> None:
    # Small dark-mode screenshot (400x200, luminance ~20)
    dark_arr = np.full((200, 400, 3), 20, dtype=np.uint8)
    dark_arr[90:110, 100:300] = (240, 240, 240)

    prepared = load_and_prepare(dark_arr)
    assert prepared.orig_width == 400
    assert prepared.ocr_width == 800
    assert prepared.ocr_height == 400
    assert prepared.scale_x == pytest.approx(2.0)
    assert prepared.is_dark_mode is True
    assert prepared.dark_variant_rgb is not None
    # Primary OCR image must remain dark-background (not destructively inverted)
    assert int(prepared.ocr_rgb[10, 10, 0]) == 20
    # Secondary dark variant is inverted so background becomes bright
    assert int(prepared.dark_variant_rgb[10, 10, 0]) > 200

    # Large 4K screenshot must NOT be upscaled
    uhd_arr = np.full((2160, 3840, 3), 245, dtype=np.uint8)
    uhd_prep = load_and_prepare(uhd_arr)
    assert uhd_prep.ocr_width == 3840
    assert uhd_prep.scale_x == 1.0
    assert uhd_prep.is_dark_mode is False
    assert uhd_prep.dark_variant_rgb is None


def test_prep_rejects_oversized_and_invalid_inputs(tmp_path: Path) -> None:
    arr = np.zeros((100, 100, 3), dtype=np.uint8)
    with pytest.raises(ImagePrepError, match="safety limit"):
        load_and_prepare(arr, max_pixels=5_000)

    with pytest.raises(ImagePrepError, match="not found"):
        load_and_prepare(tmp_path / "missing.png")

    with pytest.raises(ImagePrepError, match="empty"):
        load_and_prepare(b"")


def test_polygon_mapping_and_from_polygon() -> None:
    arr = np.full((100, 200, 3), 240, dtype=np.uint8)
    prepared = load_and_prepare(arr)
    assert prepared.scale_x == pytest.approx(2.0)

    mapped_poly = prepared.map_polygon_to_original(
        [(20.0, 40.0), (100.0, 20.0), (120.0, 60.0), (40.0, 80.0)]
    )
    assert mapped_poly == ((10, 20), (50, 10), (60, 30), (20, 40))
    assert BoundingBox.from_polygon(mapped_poly, 200, 100) == BoundingBox(
        x=10, y=10, width=50, height=30
    )
