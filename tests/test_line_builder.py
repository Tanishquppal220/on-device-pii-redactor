"""Tests for pluggable OCR backends, line reconstruction, and O1-O6 loopholes."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFont

from pii_redactor.models import BoundingBox, WordBox
from pii_redactor.ocr import (
    OCRBackend,
    RapidOCRBackend,
    TesseractBackend,
    boxes_for_char_range,
    build_lines,
    deduplicate_word_boxes,
)
from pii_redactor.prep import load_and_prepare


def _wb(text: str, x: int, y: int, w: int, h: int, conf: float = 0.95) -> WordBox:
    return WordBox(text=text, box=BoundingBox(x=x, y=y, width=w, height=h), confidence=conf)


def test_build_lines_reconstructs_spaced_id_and_slices_exact_boxes() -> None:
    words = [
        _wb("5678", x=100, y=50, w=42, h=18),
        _wb("Aadhaar:", x=10, y=50, w=68, h=18),
        _wb("9012", x=152, y=50, w=42, h=18),
        _wb("2341", x=48, y=50, w=42, h=18),
    ]

    lines = build_lines(words)
    assert len(lines) == 1
    line = lines[0]
    assert line.text == "Aadhaar: 2341 5678 9012"

    start = line.text.index("2341 5678 9012")
    end = start + len("2341 5678 9012")
    sliced = boxes_for_char_range(line, start, end)
    assert sliced == [
        BoundingBox(x=48, y=50, width=42, height=18),
        BoundingBox(x=100, y=50, width=42, height=18),
        BoundingBox(x=152, y=50, width=42, height=18),
    ]


def test_build_lines_splits_multicolumn_rows_o3() -> None:
    # Sidebar word at x=20 and table cell at x=420 share y=100 -> must stay separate lines.
    words = [
        _wb("Dashboard", x=20, y=100, w=80, h=18),
        _wb("2341", x=420, y=100, w=45, h=18),
        _wb("5678", x=475, y=100, w=45, h=18),
    ]

    lines = build_lines(words)
    assert len(lines) == 2
    assert lines[0].text == "Dashboard"
    assert lines[1].text == "2341 5678"


def test_glued_label_and_secret_masks_full_wordbox_o6() -> None:
    words = [_wb("PAN:ABCDE1234F", x=20, y=30, w=150, h=20)]
    lines = build_lines(words)
    assert len(lines) == 1
    line = lines[0]
    start = line.text.index("ABCDE1234F")
    end = start + len("ABCDE1234F")
    assert boxes_for_char_range(line, start, end) == [BoundingBox(x=20, y=30, width=150, height=20)]


def test_deduplicate_word_boxes_suppresses_dark_mode_duplicates_o4() -> None:
    primary = [_wb("Secret123", x=100, y=50, w=90, h=20, conf=0.82)]
    secondary = [
        _wb("Secret123", x=101, y=50, w=89, h=20, conf=0.96),
        _wb("ExtraToken", x=220, y=50, w=95, h=20, conf=0.90),
    ]
    merged = deduplicate_word_boxes(primary, secondary)
    assert len(merged) == 2
    texts = {w.text for w in merged}
    assert texts == {"Secret123", "ExtraToken"}
    # Higher confidence dark-variant box wins for Secret123.
    secret_box = next(w for w in merged if w.text == "Secret123")
    assert secret_box.confidence == 0.96


def test_rapidocr_backend_splits_phrase_and_converts_rgb_to_bgr_o1_o2() -> None:
    # RGB image (R=200, G=50, B=10); RapidOCR must receive BGR (B=10, G=50, R=200).
    rgb = np.full((100, 300, 3), (200, 50, 10), dtype=np.uint8)
    prepared = load_and_prepare(rgb, upscale_min_width=0, upscale_min_dim=0)

    seen_channels: list[tuple[int, int, int]] = []

    def fake_rapidocr(img_bgr: NDArray[np.uint8], **kwargs: Any) -> tuple[list[Any], list[float]]:
        assert kwargs.get("return_word_box") is True
        seen_channels.append(tuple(int(c) for c in img_bgr[0, 0]))  # type: ignore[arg-type]
        phrase = "Password: abc123"
        # Build 16 character polygons across x=20..180
        char_polys = [
            [[20 + i * 10, 20], [30 + i * 10, 20], [30 + i * 10, 40], [20 + i * 10, 40]]
            for i in range(len(phrase))
        ]
        res = [
            [
                [[20.0, 20.0], [180.0, 20.0], [180.0, 40.0], [20.0, 40.0]],
                phrase,
                0.97,
                char_polys,
            ]
        ]
        return res, [0.01]

    backend = RapidOCRBackend(engine=fake_rapidocr)
    assert isinstance(backend, OCRBackend)
    words = backend.extract_words(prepared)

    assert seen_channels == [(10, 50, 200)]
    assert [w.text for w in words] == ["Password:", "abc123"]
    assert words[0].box == BoundingBox(x=20, y=20, width=90, height=20)
    assert words[1].box == BoundingBox(x=120, y=20, width=60, height=20)


def test_tesseract_backend_filters_invalid_rows_o5() -> None:
    rgb = np.full((100, 300, 3), 240, dtype=np.uint8)
    prepared = load_and_prepare(rgb, upscale_min_width=0, upscale_min_dim=0)

    def fake_tess(_: NDArray[np.uint8]) -> dict[str, list[Any]]:
        return {
            "text": ["", "   ", "Password:", "Secret99", "noise"],
            "conf": [-1, 95, 92, 88, 12],
            "left": [0, 5, 20, 120, 220],
            "top": [0, 5, 30, 30, 30],
            "width": [300, 10, 80, 75, 40],
            "height": [100, 10, 20, 20, 20],
        }

    backend = TesseractBackend(min_confidence=0.35, data_fn=fake_tess)
    assert isinstance(backend, OCRBackend)
    words = backend.extract_words(prepared)
    assert [w.text for w in words] == ["Password:", "Secret99"]
    assert words[0].confidence == 0.92


def test_real_ocr_backends_extract_from_synthetic_screenshot() -> None:
    # Draw crisp synthetic screenshot text large enough for clean OCR across backends.
    img = Image.new("RGB", (700, 220), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=28)
    draw.text((30, 35), "Password: MyTestPwd9", fill=(10, 10, 10), font=font)
    draw.text((30, 110), "2341 5678 9012", fill=(10, 10, 10), font=font)

    prepared = load_and_prepare(np.asarray(img, dtype=np.uint8))

    for backend in (RapidOCRBackend(), TesseractBackend()):
        words = backend.extract_words(prepared)
        lines = build_lines(words)
        joined = " ".join(line.text for line in lines)
        assert "MyTestPwd9" in joined, f"{backend.name} missed password token: {joined!r}"
        assert "2341" in joined and "9012" in joined, f"{backend.name} missed digits: {joined!r}"
        # Every extracted WordBox must stay within original image bounds.
        for word in words:
            assert 0 <= word.box.x < word.box.x2 <= prepared.orig_width
            assert 0 <= word.box.y < word.box.y2 <= prepared.orig_height
