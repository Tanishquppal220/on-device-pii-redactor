"""Horizontal line clustering and character-span to WordBox coordinate mapping."""

from __future__ import annotations

from collections.abc import Sequence
from statistics import median

from pii_redactor.models import BoundingBox, CharSpan, TextLine, WordBox


def _vertical_overlap_ratio(a: BoundingBox, b: BoundingBox) -> float:
    """Return vertical overlap divided by the shorter box height."""
    top = max(a.y, b.y)
    bottom = min(a.y2, b.y2)
    if bottom <= top:
        return 0.0
    min_h = min(a.height, b.height)
    return (bottom - top) / min_h if min_h > 0 else 0.0


def _union_boxes(boxes: Sequence[BoundingBox]) -> BoundingBox:
    """Return the tightest bounding box enclosing all input boxes."""
    x1 = min(box.x for box in boxes)
    y1 = min(box.y for box in boxes)
    x2 = max(box.x2 for box in boxes)
    y2 = max(box.y2 for box in boxes)
    return BoundingBox(x=x1, y=y1, width=x2 - x1, height=y2 - y1)


def _segment_to_text_line(segment: Sequence[WordBox]) -> TextLine:
    """Assemble a left-to-right WordBox segment into a TextLine with CharSpans."""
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


def build_lines(
    words: Sequence[WordBox],
    *,
    min_y_overlap_ratio: float = 0.5,
    max_column_gap_ratio: float = 2.0,
    min_column_gap_px: float = 24.0,
) -> list[TextLine]:
    """Cluster WordBoxes into horizontal lines, splitting wide column gaps."""
    if not words:
        return []

    sorted_by_y = sorted(words, key=lambda w: (w.box.y + w.box.height / 2.0, w.box.x))

    # Group into vertical rows first using overlap with row median/representative box.
    rows: list[list[WordBox]] = []
    row_reps: list[BoundingBox] = []
    for word in sorted_by_y:
        best_row_idx: int | None = None
        best_overlap = 0.0
        for idx, rep in enumerate(row_reps):
            overlap = _vertical_overlap_ratio(word.box, rep)
            if overlap >= min_y_overlap_ratio and overlap > best_overlap:
                best_overlap = overlap
                best_row_idx = idx

        if best_row_idx is None:
            rows.append([word])
            row_reps.append(word.box)
        else:
            rows[best_row_idx].append(word)
            row_reps[best_row_idx] = _union_boxes([w.box for w in rows[best_row_idx]])

    lines: list[TextLine] = []
    for row in rows:
        row_sorted = sorted(row, key=lambda w: w.box.x)
        median_h = median(w.box.height for w in row_sorted)
        gap_limit = max(min_column_gap_px, max_column_gap_ratio * median_h)

        current_segment: list[WordBox] = [row_sorted[0]]
        for word in row_sorted[1:]:
            prev_word = current_segment[-1]
            horizontal_gap = word.box.x - prev_word.box.x2
            if horizontal_gap > gap_limit:
                lines.append(_segment_to_text_line(current_segment))
                current_segment = [word]
            else:
                current_segment.append(word)
        lines.append(_segment_to_text_line(current_segment))

    lines.sort(key=lambda ln: (ln.box.y, ln.box.x))
    return lines


def boxes_for_char_range(line: TextLine, start: int, end: int) -> list[BoundingBox]:
    """Return all WordBox bounding boxes overlapping [start, end) in a TextLine."""
    if start < 0 or end <= start:
        raise ValueError(f"Invalid character range [{start}, {end})")

    matched: list[BoundingBox] = []
    for span in line.spans:
        if span.start < end and span.end > start:
            matched.append(line.words[span.word_index].box)
    return matched
