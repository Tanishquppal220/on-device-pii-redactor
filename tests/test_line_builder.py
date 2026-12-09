"""Tests for pluggable OCR backends, line reconstruction, and O1-O6 loopholes."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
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
    estimate_dominant_angle,
    word_boxes_for_char_range,
)
from pii_redactor.ocr.base import split_phrase_into_words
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


def _rotated_word(text: str, cx: float, cy: float, w: float, h: float, deg: float) -> WordBox:
    """Create a synthetic WordBox whose polygon is rotated by `deg` degrees (screen coords)."""
    rad = math.radians(deg)
    ux, uy = math.cos(rad), math.sin(rad)
    vx, vy = -uy, ux
    hw, hh = w / 2.0, h / 2.0
    corners = [
        (round(cx - hw * ux - hh * vx), round(cy - hw * uy - hh * vy)),
        (round(cx + hw * ux - hh * vx), round(cy + hw * uy - hh * vy)),
        (round(cx + hw * ux + hh * vx), round(cy + hw * uy + hh * vy)),
        (round(cx - hw * ux + hh * vx), round(cy - hw * uy + hh * vy)),
    ]
    xs = [pt[0] for pt in corners]
    ys = [pt[1] for pt in corners]
    box = BoundingBox(
        x=min(xs),
        y=min(ys),
        width=max(xs) - min(xs),
        height=max(ys) - min(ys),
    )
    return WordBox(text=text, box=box, confidence=0.98, polygon=tuple(corners))


def test_build_lines_reconstructs_45_and_60_degree_diagonal_words() -> None:
    # Words placed along a -45 degree diagonal (realistic ~14px word gap).
    words = [
        _rotated_word("9012", cx=290, cy=210, w=50, h=20, deg=-45.0),
        _rotated_word("2341", cx=200, cy=300, w=50, h=20, deg=-45.0),
        _rotated_word("5678", cx=245, cy=255, w=50, h=20, deg=-45.0),
    ]
    assert estimate_dominant_angle(words) == pytest.approx(-45.0, abs=1.5)

    lines = build_lines(words)
    assert len(lines) == 1
    assert lines[0].text == "2341 5678 9012"

    matched_words = word_boxes_for_char_range(lines[0], 0, len(lines[0].text))
    assert len(matched_words) == 3
    assert all(w.polygon is not None and len(w.polygon) == 4 for w in matched_words)

    # Also verify +60 degree diagonal words stitch cleanly.
    rad60 = math.radians(60.0)
    step = 62.0
    words_60 = [
        _rotated_word(
            "5678",
            cx=150 + step * math.cos(rad60),
            cy=150 + step * math.sin(rad60),
            w=50,
            h=20,
            deg=60.0,
        ),
        _rotated_word("2341", cx=150.0, cy=150.0, w=50, h=20, deg=60.0),
    ]
    lines_60 = build_lines(words_60)
    assert len(lines_60) == 1
    assert lines_60[0].text == "2341 5678"


def test_build_lines_keeps_mixed_angle_blocks_separate() -> None:
    # Horizontal line at 0 deg + tilted card line at +60 deg must remain separate TextLines.
    upright = [
        _wb("User:", x=30, y=50, w=50, h=18),
        _wb("Aarav", x=90, y=50, w=60, h=18),
    ]
    tilted = [
        _rotated_word("2341", cx=200, cy=250, w=50, h=18, deg=60.0),
        _rotated_word("5678", cx=235, cy=310, w=50, h=18, deg=60.0),
    ]
    lines = build_lines(upright + tilted)
    texts = {line.text for line in lines}
    assert texts == {"User: Aarav", "2341 5678"}


def test_real_rapidocr_handles_45_60_and_180_degree_rotated_photos() -> None:
    img = Image.new("RGB", (700, 300), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=28)
    draw.text((80, 110), "Password: Secret99", fill=(10, 10, 10), font=font)
    draw.text((80, 170), "2341 5678 9012", fill=(10, 10, 10), font=font)

    backend = RapidOCRBackend()
    for angle in (45, 60, 180):
        rotated = img.rotate(angle, expand=True, fillcolor=(255, 255, 255))
        prepared = load_and_prepare(np.asarray(rotated, dtype=np.uint8))
        words = backend.extract_words(prepared)
        lines = build_lines(words)
        joined = " ".join(line.text for line in lines)

        assert "Secret99" in joined, f"angle={angle} missed Secret99: {joined!r}"
        assert "2341" in joined and "9012" in joined, f"angle={angle} missed digits: {joined!r}"

        for word in words:
            assert word.polygon is not None and len(word.polygon) == 4
            for px, py in word.polygon:
                assert 0 <= px <= prepared.orig_width
                assert 0 <= py <= prepared.orig_height

        # At 180 degrees, 'Secret99' lies on the LEFT of 'Password:' in image coordinates.
        if angle == 180:
            pwd_label = next(w for w in words if "Password" in w.text)
            secret_word = next(w for w in words if "Secret99" in w.text)
            assert secret_word.box.x < pwd_label.box.x


def test_split_phrase_into_words_normalizes_br_bl_tl_tr_polygon_direction() -> None:
    rgb = np.full((200, 620, 3), 255, dtype=np.uint8)
    prepared = load_and_prepare(rgb, upscale_min_width=0, upscale_min_dim=0)
    phrase_poly = ((548.0, 114.0), (41.0, 114.0), (41.0, 94.0), (548.0, 94.0))
    phrase_xywh = (41.0, 94.0, 507.0, 20.0)

    upright_words = split_phrase_into_words(
        "AWS_ACCESS_KEY_ID=AKIAIOSFODNN7EXAMPLE",
        phrase_xywh,
        0.98,
        prepared,
        char_polygons=None,
        phrase_polygon=phrase_poly,
        is_upside_down=False,
    )
    assert len(upright_words) == 1
    assert upright_words[0].polygon is not None
    assert upright_words[0].polygon[0][0] < upright_words[0].polygon[1][0]

    upside_down_words = split_phrase_into_words(
        "AWS_ACCESS_KEY_ID=AKIAIOSFODNN7EXAMPLE",
        phrase_xywh,
        0.98,
        prepared,
        char_polygons=None,
        phrase_polygon=phrase_poly,
        is_upside_down=True,
    )
    assert len(upside_down_words) == 1
    assert upside_down_words[0].polygon is not None
    assert upside_down_words[0].polygon[0][0] > upside_down_words[0].polygon[1][0]


def test_rapidocr_cls_majority_upright_rejects_false_180_outlier_and_flips_1_0() -> None:
    rgb = np.full((260, 420, 3), 240, dtype=np.uint8)
    prepared = load_and_prepare(rgb, upscale_min_width=0, upscale_min_dim=0)

    def _make_row(y: int, phrase: str) -> list[Any]:
        char_polys = [
            [[20 + i * 12, y], [32 + i * 12, y], [32 + i * 12, y + 20], [20 + i * 12, y + 20]]
            for i in range(len(phrase))
        ]
        end_x = 20.0 + len(phrase) * 12.0
        return [
            [[20.0, float(y)], [end_x, float(y)], [end_x, float(y + 20)], [20.0, float(y + 20)]],
            phrase,
            0.98,
            char_polys,
        ]

    class _FakeClsRapidOCREngine:
        def __init__(self, cls_votes: list[tuple[str, float]]) -> None:
            self._cls_votes = cls_votes

        def __call__(
            self, img_bgr: NDArray[np.uint8], **kwargs: Any
        ) -> tuple[list[Any], list[float]]:
            assert kwargs.get("return_word_box") is True
            rows = [
                _make_row(20, "ENV=1"),
                _make_row(60, "MODE=dev"),
                _make_row(100, "PORT=8080"),
                _make_row(140, "KEY=SECRET99"),
            ]
            return rows, [0.01]

        def get_crop_img_list(
            self, bgr_image: NDArray[np.uint8], np_polys: list[NDArray[np.float32]]
        ) -> list[NDArray[np.uint8]]:
            return [bgr_image[:10, :10] for _ in np_polys]

        def text_cls(
            self, crops: list[NDArray[np.uint8]]
        ) -> tuple[list[NDArray[np.uint8]], list[tuple[str, float]], float]:
            return crops, self._cls_votes, 0.001

    # False '180' at 0.89 amidst strong '0' votes must stay upright (char_polys NOT reversed).
    upright_backend = RapidOCRBackend(
        engine=_FakeClsRapidOCREngine(
            [("0", 0.99), ("0", 0.98), ("0", 1.0), ("180", 0.89)]
        )
    )
    upright_words = upright_backend.extract_words(prepared)
    key_word = next(w for w in upright_words if w.text == "KEY=SECRET99")
    assert key_word.polygon is not None
    assert key_word.polygon[0][0] < key_word.polygon[1][0]

    # Genuine '180' at 1.0 flips cleanly even amidst '0' votes (char_polys reversed -> R-to-L).
    flipped_backend = RapidOCRBackend(
        engine=_FakeClsRapidOCREngine(
            [("0", 0.99), ("0", 0.98), ("0", 1.0), ("180", 1.0)]
        )
    )
    flipped_words = flipped_backend.extract_words(prepared)
    flipped_key_word = next(w for w in flipped_words if w.text == "KEY=SECRET99")
    assert flipped_key_word.polygon is not None
    assert flipped_key_word.polygon[0][0] > flipped_key_word.polygon[1][0]
