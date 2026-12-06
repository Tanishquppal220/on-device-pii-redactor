"""Horizontal and angle-aware line clustering with character-span mapping."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import median

from pii_redactor.models import BoundingBox, CharSpan, TextLine, WordBox

_ZERO_ANGLE_SNAP_RAD = math.radians(2.0)
_DEFAULT_ANGLE_BUCKET_TOL_RAD = math.radians(15.0)


@dataclass(frozen=True, slots=True)
class VirtualRect:
    """Axis-aligned rectangle in a rotated virtual-upright coordinate frame."""

    x: float
    y: float
    width: float
    height: float

    @property
    def x2(self) -> float:
        return self.x + self.width

    @property
    def y2(self) -> float:
        return self.y + self.height

    @property
    def cx(self) -> float:
        return self.x + self.width / 2.0

    @property
    def cy(self) -> float:
        return self.y + self.height / 2.0


def _word_angle_and_weight(word: WordBox) -> tuple[float, float]:
    """Return baseline reading angle (radians) and length weight for a WordBox."""
    if word.polygon is not None and len(word.polygon) >= 2:
        p0, p1 = word.polygon[0], word.polygon[1]
        dx = float(p1[0] - p0[0])
        dy = float(p1[1] - p0[1])
        length = math.hypot(dx, dy)
        if length >= 2.0:
            angle = math.atan2(dy, dx)
            if abs(angle) <= _ZERO_ANGLE_SNAP_RAD:
                return (0.0, length)
            return (angle, length)
    return (0.0, float(word.box.width))


def _circular_angle_diff(a: float, b: float) -> float:
    """Return smallest absolute difference in [0, pi] between two angles."""
    return abs(math.atan2(math.sin(a - b), math.cos(a - b)))


def _circular_mean(angles_and_weights: Sequence[tuple[float, float]]) -> float:
    """Compute weighted circular mean angle in radians."""
    sum_sin = sum(w * math.sin(a) for a, w in angles_and_weights)
    sum_cos = sum(w * math.cos(a) for a, w in angles_and_weights)
    if abs(sum_sin) < 1e-9 and abs(sum_cos) < 1e-9:
        return 0.0
    mean_angle = math.atan2(sum_sin, sum_cos)
    return 0.0 if abs(mean_angle) <= _ZERO_ANGLE_SNAP_RAD else mean_angle


def estimate_dominant_angle(words: Sequence[WordBox]) -> float:
    """Estimate dominant text baseline angle in degrees in (-180, 180]."""
    if not words:
        return 0.0
    weighted = [_word_angle_and_weight(w) for w in words]
    return math.degrees(_circular_mean(weighted))


def to_virtual_rect(word: WordBox, theta: float) -> VirtualRect:
    """Project a WordBox (polygon preferred) into a frame rotated by -theta."""
    if theta == 0.0:
        b = word.box
        return VirtualRect(
            x=float(b.x), y=float(b.y), width=float(b.width), height=float(b.height)
        )

    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    pts: Sequence[tuple[int, int]] = (
        word.polygon
        if word.polygon is not None
        else (
            (word.box.x, word.box.y),
            (word.box.x2, word.box.y),
            (word.box.x2, word.box.y2),
            (word.box.x, word.box.y2),
        )
    )
    xs = [px * cos_t + py * sin_t for px, py in pts]
    ys = [-px * sin_t + py * cos_t for px, py in pts]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    return VirtualRect(
        x=min_x,
        y=min_y,
        width=max(1.0, max_x - min_x),
        height=max(1.0, max_y - min_y),
    )


def group_words_by_orientation(
    words: Sequence[WordBox],
    *,
    angle_bucket_tolerance_deg: float = 15.0,
) -> list[tuple[float, list[WordBox]]]:
    """Partition words into orientation buckets and return (mean_theta_rad, bucket_words)."""
    if not words:
        return []
    tol_rad = (
        math.radians(angle_bucket_tolerance_deg)
        if angle_bucket_tolerance_deg > 0
        else _DEFAULT_ANGLE_BUCKET_TOL_RAD
    )
    buckets: list[tuple[list[WordBox], list[tuple[float, float]]]] = []
    bucket_means: list[float] = []
    for word in words:
        angle, weight = _word_angle_and_weight(word)
        placed = False
        for idx, mean_ang in enumerate(bucket_means):
            if _circular_angle_diff(angle, mean_ang) <= tol_rad:
                buckets[idx][0].append(word)
                buckets[idx][1].append((angle, weight))
                bucket_means[idx] = _circular_mean(buckets[idx][1])
                placed = True
                break
        if not placed:
            buckets.append(([word], [(angle, weight)]))
            bucket_means.append(angle)
    return [(theta, b_words) for (b_words, _), theta in zip(buckets, bucket_means, strict=True)]


def _vertical_overlap_ratio(a: VirtualRect, b: VirtualRect) -> float:
    """Return vertical overlap divided by the shorter virtual rect height."""
    top = max(a.y, b.y)
    bottom = min(a.y2, b.y2)
    if bottom <= top:
        return 0.0
    min_h = min(a.height, b.height)
    return (bottom - top) / min_h if min_h > 0.0 else 0.0


def _union_virtual_rects(rects: Sequence[VirtualRect]) -> VirtualRect:
    x1 = min(r.x for r in rects)
    y1 = min(r.y for r in rects)
    x2 = max(r.x2 for r in rects)
    y2 = max(r.y2 for r in rects)
    return VirtualRect(x=x1, y=y1, width=x2 - x1, height=y2 - y1)


def _union_boxes(boxes: Sequence[BoundingBox]) -> BoundingBox:
    """Return the tightest bounding box enclosing all input boxes."""
    x1 = min(box.x for box in boxes)
    y1 = min(box.y for box in boxes)
    x2 = max(box.x2 for box in boxes)
    y2 = max(box.y2 for box in boxes)
    return BoundingBox(x=x1, y=y1, width=x2 - x1, height=y2 - y1)


def _segment_to_text_line(segment: Sequence[WordBox]) -> TextLine:
    """Assemble an ordered WordBox segment into a TextLine with CharSpans."""
    parts: list[str] = []
    spans: list[CharSpan] = []
    cursor = 0

    for idx, word in enumerate(segment):
        if idx > 0:
            parts.append(" ")
            cursor += 1
        start = cursor
        end = start + len(word.text)
        parts.append(word.text)
        spans.append(CharSpan(start=start, end=end, word_index=idx))
        cursor = end

    return TextLine(
        text="".join(parts),
        words=tuple(segment),
        spans=tuple(spans),
        box=_union_boxes([w.box for w in segment]),
    )


def _cluster_orientation_bucket(
    bucket_words: Sequence[WordBox],
    theta: float,
    min_y_overlap_ratio: float,
    max_column_gap_ratio: float,
    min_column_gap_px: float,
) -> list[tuple[float, float, TextLine]]:
    """Cluster words sharing orientation `theta` into TextLines in virtual upright space."""
    items = [(word, to_virtual_rect(word, theta)) for word in bucket_words]
    items.sort(key=lambda pair: (pair[1].y + pair[1].height / 2.0, pair[1].x))

    rows: list[list[tuple[WordBox, VirtualRect]]] = []
    row_reps: list[VirtualRect] = []
    for word, vrect in items:
        best_row_idx: int | None = None
        best_overlap = 0.0
        for idx, rep in enumerate(row_reps):
            overlap = _vertical_overlap_ratio(vrect, rep)
            if overlap >= min_y_overlap_ratio and overlap > best_overlap:
                best_overlap = overlap
                best_row_idx = idx

        if best_row_idx is None:
            rows.append([(word, vrect)])
            row_reps.append(vrect)
        else:
            rows[best_row_idx].append((word, vrect))
            row_reps[best_row_idx] = _union_virtual_rects([r for _, r in rows[best_row_idx]])

    lines_with_order: list[tuple[float, float, TextLine]] = []
    for row in rows:
        row_sorted = sorted(row, key=lambda pair: pair[1].x)
        median_h = median(r.height for _, r in row_sorted)
        gap_limit = max(min_column_gap_px, max_column_gap_ratio * median_h)

        current_segment: list[tuple[WordBox, VirtualRect]] = [row_sorted[0]]
        for pair in row_sorted[1:]:
            prev_rect = current_segment[-1][1]
            horizontal_gap = pair[1].x - prev_rect.x2
            if horizontal_gap > gap_limit:
                seg_rect = _union_virtual_rects([r for _, r in current_segment])
                lines_with_order.append(
                    (seg_rect.y, seg_rect.x, _segment_to_text_line([w for w, _ in current_segment]))
                )
                current_segment = [pair]
            else:
                current_segment.append(pair)

        seg_rect = _union_virtual_rects([r for _, r in current_segment])
        lines_with_order.append(
            (seg_rect.y, seg_rect.x, _segment_to_text_line([w for w, _ in current_segment]))
        )

    return lines_with_order


def build_lines(
    words: Sequence[WordBox],
    *,
    min_y_overlap_ratio: float = 0.5,
    max_column_gap_ratio: float = 2.0,
    min_column_gap_px: float = 24.0,
    angle_bucket_tolerance_deg: float = 15.0,
) -> list[TextLine]:
    """Cluster WordBoxes into lines across arbitrary orientations, splitting column gaps."""
    if not words:
        return []

    all_lines: list[tuple[float, float, TextLine]] = []
    for theta, bucket_words in group_words_by_orientation(
        words, angle_bucket_tolerance_deg=angle_bucket_tolerance_deg
    ):
        all_lines.extend(
            _cluster_orientation_bucket(
                bucket_words=bucket_words,
                theta=theta,
                min_y_overlap_ratio=min_y_overlap_ratio,
                max_column_gap_ratio=max_column_gap_ratio,
                min_column_gap_px=min_column_gap_px,
            )
        )

    all_lines.sort(key=lambda item: (item[0], item[1]))
    return [line for _, _, line in all_lines]


def word_boxes_for_char_range(line: TextLine, start: int, end: int) -> list[WordBox]:
    """Return all WordBox items overlapping [start, end) in a TextLine."""
    if start < 0 or end <= start:
        raise ValueError(f"Invalid character range [{start}, {end})")

    matched: list[WordBox] = []
    for span in line.spans:
        if span.start < end and span.end > start:
            matched.append(line.words[span.word_index])
    return matched


def boxes_for_char_range(line: TextLine, start: int, end: int) -> list[BoundingBox]:
    """Return all WordBox bounding boxes overlapping [start, end) in a TextLine."""
    return [word.box for word in word_boxes_for_char_range(line, start, end)]
