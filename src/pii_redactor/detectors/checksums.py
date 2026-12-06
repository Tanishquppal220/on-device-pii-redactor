"""Deterministic checksum validators, OCR lookalike normalization, and entropy helpers."""

from __future__ import annotations

import math
from collections import Counter

_VERHOEFF_D: tuple[tuple[int, ...], ...] = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)

_VERHOEFF_P: tuple[tuple[int, ...], ...] = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)

_VERHOEFF_INV: tuple[int, ...] = (0, 4, 3, 2, 1, 5, 6, 7, 8, 9)

_OCR_DIGIT_MAP: dict[str, str] = {
    "O": "0",
    "o": "0",
    "I": "1",
    "l": "1",
    "|": "1",
    "S": "5",
    "s": "5",
    "B": "8",
    "Z": "2",
    "z": "2",
}


def verhoeff_check(digits: str) -> bool:
    """Validate an arbitrary-length ASCII digit string using the Verhoeff algorithm."""
    if not digits or not digits.isascii() or not digits.isdigit():
        return False
    checksum = 0
    for idx, ch in enumerate(reversed(digits)):
        checksum = _VERHOEFF_D[checksum][_VERHOEFF_P[idx % 8][int(ch)]]
    return checksum == 0


def verhoeff_compute_check_digit(payload: str) -> str:
    """Compute the trailing Verhoeff check digit for a digit payload."""
    if not payload or not payload.isascii() or not payload.isdigit():
        raise ValueError("Verhoeff payload must be non-empty ASCII digits")
    checksum = 0
    for idx, ch in enumerate(reversed(payload)):
        checksum = _VERHOEFF_D[checksum][_VERHOEFF_P[(idx + 1) % 8][int(ch)]]
    return str(_VERHOEFF_INV[checksum])


def verhoeff_validate(digits: str) -> bool:
    """Validate a 12-digit Aadhaar candidate (leading 2-9 + Verhoeff checksum)."""
    return (
        len(digits) == 12
        and digits[0] in "23456789"
        and len(set(digits)) > 1
        and verhoeff_check(digits)
    )


def luhn_validate(digits: str) -> bool:
    """Validate a 13-19 digit payment card number using the Luhn checksum."""
    if not (13 <= len(digits) <= 19) or not digits.isascii() or not digits.isdigit():
        return False
    if len(set(digits)) <= 1:
        return False

    total = 0
    for idx, ch in enumerate(reversed(digits)):
        val = int(ch)
        if idx % 2 == 1:
            val *= 2
            if val > 9:
                val -= 9
        total += val
    return total % 10 == 0


def luhn_compute_check_digit(payload: str) -> str:
    """Compute the trailing Luhn check digit for a digit payload."""
    if not payload or not payload.isascii() or not payload.isdigit():
        raise ValueError("Luhn payload must be non-empty ASCII digits")
    total = 0
    for idx, ch in enumerate(reversed(payload)):
        val = int(ch)
        if idx % 2 == 0:
            val *= 2
            if val > 9:
                val -= 9
        total += val
    return str((10 - (total % 10)) % 10)


def is_valid_card_iin(digits: str) -> bool:
    """Return True if digits match a recognized major payment network IIN/BIN prefix."""
    length = len(digits)
    if not (13 <= length <= 19) or not digits.isdigit():
        return False

    if digits.startswith("4") and length in (13, 16, 19):
        return True
    if length == 15 and digits[:2] in ("34", "37"):
        return True
    if length == 16:
        p2 = int(digits[:2])
        p4 = int(digits[:4])
        if 51 <= p2 <= 55 or 2221 <= p4 <= 2720:
            return True
    if length in (16, 19) and (
        digits[:2] in ("60", "65", "81", "82") or 622126 <= int(digits[:6]) <= 622925
    ):
        return True
    return length >= 16 and 3528 <= int(digits[:4]) <= 3589


def normalize_ocr_digits(text: str) -> str:
    """Replace common OCR digit lookalikes (O->0, I/l/|->1, S->5, B->8, Z->2)."""
    return "".join(_OCR_DIGIT_MAP.get(ch, ch) for ch in text)


def try_normalize_digits(raw: str, *, min_digit_ratio: float = 0.80) -> str | None:
    """Normalize a candidate ID string to digits if >= min_digit_ratio are real digits."""
    compact = raw.replace(" ", "").replace("-", "")
    if not compact:
        return None

    real_digits = 0
    out_chars: list[str] = []
    for ch in compact:
        if "0" <= ch <= "9":
            real_digits += 1
            out_chars.append(ch)
        elif ch in _OCR_DIGIT_MAP:
            out_chars.append(_OCR_DIGIT_MAP[ch])
        else:
            return None

    if real_digits / len(compact) < min_digit_ratio:
        return None
    return "".join(out_chars)


def shannon_entropy(text: str) -> float:
    """Compute Shannon entropy in bits per character."""
    if not text:
        return 0.0
    length = len(text)
    counts = Counter(text)
    return -sum((count / length) * math.log2(count / length) for count in counts.values())
