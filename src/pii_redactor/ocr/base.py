"""Pluggable OCR backend protocol and shared box/word-splitting helpers."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from pii_redactor.models import BoundingBox, WordBox
from pii_redactor.prep import PreparedImage

_TOKEN_RE = re.compile(r"\S+")


@runtime_checkable
class OCRBackend(Protocol):
    """Interface for local OCR engines returning original-pixel WordBoxes."""

    @property
    def name(self) -> str:
        """Human-readable identifier of the OCR backend."""
        ...

    def extract_words(self, prepared: PreparedImage) -> list[WordBox]:
        """Run OCR on a prepared image and return WordBoxes in original coordinates."""
        ...


def box_iou(a: BoundingBox, b: BoundingBox) -> float:
    """Compute Intersection-over-Union between two bounding boxes."""
    ix1 = max(a.x, b.x)
    iy1 = max(a.y, b.y)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    union = a.area + b.area - inter
    return inter / union if union > 0 else 0.0


def box_containment(a: BoundingBox, b: BoundingBox) -> float:
    """Return intersection area divided by the smaller box's area."""
    ix1 = max(a.x, b.x)
    iy1 = max(a.y, b.y)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    min_area = min(a.area, b.area)
    return inter / min_area if min_area > 0 else 0.0


def deduplicate_word_boxes(
    primary: Sequence[WordBox],
    secondary: Sequence[WordBox],
    *,
    iou_threshold: float = 0.5,
    containment_threshold: float = 0.85,
) -> list[WordBox]:
    """Merge primary and secondary OCR passes, suppressing overlapping duplicates."""
    # Prefer higher confidence; break near-ties in favor of primary pass (tag 1 > 0).
    tagged: list[tuple[float, int, WordBox]] = [
        (word.confidence, 1, word) for word in primary
    ] + [(word.confidence, 0, word) for word in secondary]
    tagged.sort(key=lambda item: (item[0], item[1]), reverse=True)

    kept: list[WordBox] = []
    for _, _, candidate in tagged:
        if any(
            box_iou(candidate.box, existing.box) >= iou_threshold
            or box_containment(candidate.box, existing.box) >= containment_threshold
            for existing in kept
        ):
            continue
        kept.append(candidate)
    return kept


def polygon_to_xywh(polygon: Sequence[Sequence[float]]) -> tuple[float, float, float, float] | None:
    """Convert a polygon of (x, y) points into an axis-aligned (x, y, width, height) tuple."""
    if not polygon:
        return None
    xs = [float(pt[0]) for pt in polygon]
    ys = [float(pt[1]) for pt in polygon]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    w = max_x - min_x
    h = max_y - min_y
    if w <= 0.0 or h <= 0.0:
        return None
    return (min_x, min_y, w, h)


def split_phrase_into_words(
    text: str,
    phrase_xywh: tuple[float, float, float, float],
    confidence: float,
    prepared: PreparedImage,
    char_polygons: Sequence[Sequence[Sequence[float]]] | None = None,
) -> list[WordBox]:
    """Split a phrase-level OCR result into word-level WordBoxes in original coordinates."""
    if not text or not text.strip():
        return []

    px, py, pw, ph = phrase_xywh
    total_chars = len(text)
    has_exact_chars = char_polygons is not None and len(char_polygons) == total_chars
    clamped_conf = max(0.0, min(1.0, float(confidence)))

    words: list[WordBox] = []
    for match in _TOKEN_RE.finditer(text):
        token = match.group(0)
        start, end = match.start(), match.end()

        xywh: tuple[float, float, float, float] | None = None
        if has_exact_chars and char_polygons is not None:
            token_points = [pt for poly in char_polygons[start:end] for pt in poly]
            xywh = polygon_to_xywh(token_points)

        if xywh is None:
            # Fallback: proportional horizontal slice when char polygons are unavailable.
            x0 = px + (start / total_chars) * pw
            x1 = px + (end / total_chars) * pw
            xywh = (x0, py, max(1.0, x1 - x0), ph)

        mapped = prepared.map_box_to_original(xywh[0], xywh[1], xywh[2], xywh[3])
        if mapped is not None:
            words.append(WordBox(text=token, box=mapped, confidence=clamped_conf))
    return words


def extract_with_dark_fallback(
    prepared: PreparedImage,
    run_fn: Callable[[NDArray[np.uint8], PreparedImage], list[WordBox]],
) -> list[WordBox]:
    """Run OCR on primary RGB image and merge dark-mode inverted pass when present."""
    primary_words = run_fn(prepared.ocr_rgb, prepared)
    if prepared.dark_variant_rgb is None:
        return primary_words
    secondary_words = run_fn(prepared.dark_variant_rgb, prepared)
    return deduplicate_word_boxes(primary_words, secondary_words)
