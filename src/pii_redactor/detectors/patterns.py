"""Deterministic regex, checksum, and entropy-based PII & secret detectors."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence

from pii_redactor.detectors.checksums import (
    is_valid_card_iin,
    luhn_validate,
    shannon_entropy,
    try_normalize_digits,
    verhoeff_validate,
)
from pii_redactor.models import BoundingBox, Detection, DetectionType, Polygon, TextLine, WordBox
from pii_redactor.ocr.line_builder import word_boxes_for_char_range

_BEARER_RE = re.compile(r"\bBearer\s+([A-Za-z0-9._~+/=-]{16,})")
_KNOWN_KEY_RE = re.compile(
    r"(?<![A-Za-z0-9_-])(?:"
    r"sk-(?:live-|test-)?[A-Za-z0-9_-]{16,}"
    r"|sk_(?:live|test)_[A-Za-z0-9]{12,}"
    r"|gh[pousr]_[A-Za-z0-9_]{20,}"
    r"|github_pat_[A-Za-z0-9_]{20,}"
    r"|AIza[0-9A-Za-z_-]{20,}"
    r"|(?:AKIA|ASIA)[0-9A-Z]{16}"
    r"|xox[baprs]-[0-9A-Za-z-]{10,}"
    r"|eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"
    r")(?![A-Za-z0-9_-])"
)
_AADHAAR_RE = re.compile(
    r"(?<![A-Za-z0-9])[2-9OISBZli|](?:[\s-]?[0-9OISBZli|]){11}(?![A-Za-z0-9])"
)
_CARD_RE = re.compile(
    r"(?<![A-Za-z0-9])[0-9OISBZli|](?:[\s-]?[0-9OISBZli|]){12,18}(?![A-Za-z0-9])"
)
_PAN_RE = re.compile(
    r"(?<![A-Za-z0-9])[A-Z]{3}[ABCFGHLJPT][A-Z][0-9OISBZli|]{4}[A-Z](?![A-Za-z0-9])"
)
_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?![A-Za-z0-9])"
)
_PHONE_INDIAN_RE = re.compile(
    r"(?<![A-Za-z0-9/-])(?:\+91[\s-]?|0)?[6-9]\d{4}[\s-]?\d{5}(?![A-Za-z0-9/-])"
)
_PHONE_INTL_RE = re.compile(
    r"(?<![A-Za-z0-9/-])\+[1-9]\d{0,2}[\s.-]?(?:\(?\d{2,4}\)?[\s.-]?){2,4}\d{2,4}(?![A-Za-z0-9/-])"
)
_TOKEN_RE = re.compile(r"\S+")
_UUID_RE = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)
_CARD_CONTEXT_RE = re.compile(
    r"\b(?:card|visa|mastercard|rupay|amex|debit|credit|cvv|exp|valid\s+thru)\b",
    re.IGNORECASE,
)

_HIGH_ENTROPY_MIN_LEN = 20
_HIGH_ENTROPY_THRESHOLD = 3.7


def _overlaps_claimed(start: int, end: int, claimed: Sequence[tuple[int, int]]) -> bool:
    """Return True if [start, end) overlaps any previously matched span."""
    return any(c_start < end and c_end > start for c_start, c_end in claimed)


def _has_card_grouping(raw: str) -> bool:
    """Return True if raw candidate has realistic 3-6 digit card block separators."""
    groups = re.split(r"[\s-]+", raw.strip())
    return len(groups) >= 3 and all(3 <= len(g) <= 6 for g in groups)


def _has_card_context(line_text: str) -> bool:
    """Return True if line contains payment-card context keywords."""
    return _CARD_CONTEXT_RE.search(line_text) is not None


def _merge_word_geometry(words: Sequence[WordBox]) -> tuple[BoundingBox, Polygon | None]:
    """Compute union BoundingBox and tight oriented 4-corner polygon across WordBoxes."""
    x1 = min(w.box.x for w in words)
    y1 = min(w.box.y for w in words)
    x2 = max(w.box.x2 for w in words)
    y2 = max(w.box.y2 for w in words)
    union_box = BoundingBox(x=x1, y=y1, width=x2 - x1, height=y2 - y1)

    if len(words) == 1:
        return (union_box, words[0].polygon)

    polys = [w.polygon for w in words]
    if any(p is None or len(p) < 2 for p in polys):
        return (union_box, None)

    first_poly = polys[0]
    last_poly = polys[-1]
    assert first_poly is not None and last_poly is not None

    dx = float(last_poly[1][0] - first_poly[0][0])
    dy = float(last_poly[1][1] - first_poly[0][1])
    norm = math.hypot(dx, dy)
    if norm <= 1e-6:
        dx = float(first_poly[1][0] - first_poly[0][0])
        dy = float(first_poly[1][1] - first_poly[0][1])
        norm = math.hypot(dx, dy)
    if norm <= 1e-6:
        return (union_box, None)

    ux, uy = dx / norm, dy / norm
    vx, vy = -uy, ux

    all_pts = [pt for poly in polys if poly is not None for pt in poly]
    us = [pt[0] * ux + pt[1] * uy for pt in all_pts]
    vs = [pt[0] * vx + pt[1] * vy for pt in all_pts]
    u_min, u_max = min(us), max(us)
    v_min, v_max = min(vs), max(vs)

    corners = (
        (max(0, round(u_min * ux + v_min * vx)), max(0, round(u_min * uy + v_min * vy))),
        (max(0, round(u_max * ux + v_min * vx)), max(0, round(u_max * uy + v_min * vy))),
        (max(0, round(u_max * ux + v_max * vx)), max(0, round(u_max * uy + v_max * vy))),
        (max(0, round(u_min * ux + v_max * vx)), max(0, round(u_min * uy + v_max * vy))),
    )
    return (union_box, corners)


def _emit_detection(
    line: TextLine,
    start: int,
    end: int,
    category: DetectionType,
    method: str,
    confidence: float,
    claimed: list[tuple[int, int]],
    detections: list[Detection],
) -> None:
    """Map character span [start, end) to geometry and append Detection."""
    matched_words = word_boxes_for_char_range(line, start, end)
    if not matched_words:
        return
    box, polygon = _merge_word_geometry(matched_words)
    claimed.append((start, end))
    detections.append(
        Detection(
            category=category,
            method=method,
            box=box,
            confidence=confidence,
            polygon=polygon,
        )
    )


def _is_generic_high_entropy_secret(token: str) -> bool:
    """Return True if an unprefixed token looks like a random API secret/token."""
    if len(token) < _HIGH_ENTROPY_MIN_LEN:
        return False
    lower = token.lower()
    if "://" in lower or lower.startswith(("http:", "https:")) or "/" in token:
        return False
    if _UUID_RE.match(token):
        return False

    has_digit = any("0" <= ch <= "9" for ch in token)
    has_alpha = any(ch.isalpha() for ch in token)
    if not (has_digit and has_alpha):
        return False

    return shannon_entropy(token) >= _HIGH_ENTROPY_THRESHOLD


def _detect_on_line(line: TextLine) -> list[Detection]:
    """Run all deterministic rule detectors on one reconstructed TextLine."""
    text = line.text
    claimed: list[tuple[int, int]] = []
    detections: list[Detection] = []

    # 1. Known-prefix API keys and Bearer tokens.
    for match in _BEARER_RE.finditer(text):
        start, end = match.span(1)
        if not _overlaps_claimed(start, end, claimed):
            _emit_detection(
                line, start, end, DetectionType.API_KEY, "api_key_prefix", 0.99, claimed, detections
            )

    for match in _KNOWN_KEY_RE.finditer(text):
        start, end = match.span()
        if not _overlaps_claimed(start, end, claimed):
            _emit_detection(
                line, start, end, DetectionType.API_KEY, "api_key_prefix", 0.99, claimed, detections
            )

    # 2. Aadhaar (12 digits + Verhoeff checksum + typo tolerance).
    for match in _AADHAAR_RE.finditer(text):
        start, end = match.span()
        if _overlaps_claimed(start, end, claimed):
            continue
        norm = try_normalize_digits(match.group(0), min_digit_ratio=0.80)
        if norm is not None and verhoeff_validate(norm):
            _emit_detection(
                line, start, end, DetectionType.AADHAAR, "verhoeff", 0.99, claimed, detections
            )

    # 3. Payment cards (13-19 digits + Luhn + grouping/IIN/context guard).
    line_has_card_ctx = _has_card_context(text)
    for match in _CARD_RE.finditer(text):
        start, end = match.span()
        if _overlaps_claimed(start, end, claimed):
            continue
        raw = match.group(0)
        norm = try_normalize_digits(raw, min_digit_ratio=0.80)
        if norm is None or not luhn_validate(norm):
            continue
        if _has_card_grouping(raw) or is_valid_card_iin(norm) or line_has_card_ctx:
            _emit_detection(
                line, start, end, DetectionType.CREDIT_CARD, "luhn", 0.98, claimed, detections
            )

    # 4. Indian PAN (official 4th-char entity code + typo tolerance on 4 middle digits).
    for match in _PAN_RE.finditer(text):
        start, end = match.span()
        if _overlaps_claimed(start, end, claimed):
            continue
        middle_digits = try_normalize_digits(match.group(0)[5:9], min_digit_ratio=0.75)
        if middle_digits is not None and len(middle_digits) == 4:
            _emit_detection(
                line, start, end, DetectionType.PAN, "pan_regex", 0.97, claimed, detections
            )

    # 5. Email addresses.
    for match in _EMAIL_RE.finditer(text):
        start, end = match.span()
        if not _overlaps_claimed(start, end, claimed):
            _emit_detection(
                line, start, end, DetectionType.EMAIL, "email_regex", 0.98, claimed, detections
            )

    # 6. Phone numbers (Indian mobile & formatted international).
    for regex in (_PHONE_INDIAN_RE, _PHONE_INTL_RE):
        for match in regex.finditer(text):
            start, end = match.span()
            if _overlaps_claimed(start, end, claimed):
                continue
            digit_count = sum(ch.isdigit() for ch in match.group(0))
            if 7 <= digit_count <= 15:
                _emit_detection(
                    line, start, end, DetectionType.PHONE, "phone_regex", 0.94, claimed, detections
                )

    # 7. Generic high-entropy secret tokens.
    for match in _TOKEN_RE.finditer(text):
        tok_start, tok_end = match.span()
        token_text = match.group(0)
        if "=" in token_text:
            eq_idx = token_text.index("=")
            tok_start += eq_idx + 1
            token_text = token_text[eq_idx + 1 :]

        stripped = token_text.strip("\"',;()[]{}")
        if not stripped:
            continue
        lead_trim = len(token_text) - len(token_text.lstrip("\"',;()[]{}"))
        val_start = tok_start + lead_trim
        val_end = val_start + len(stripped)

        if _overlaps_claimed(val_start, val_end, claimed):
            continue
        if _is_generic_high_entropy_secret(stripped):
            _emit_detection(
                line,
                val_start,
                val_end,
                DetectionType.API_KEY,
                "high_entropy",
                0.88,
                claimed,
                detections,
            )

    return detections


def detect_rule_pii(lines: Sequence[TextLine]) -> list[Detection]:
    """Run all deterministic Layer-2 rule detectors across reconstructed TextLines."""
    results: list[Detection] = []
    for line in lines:
        results.extend(_detect_on_line(line))
    return results
