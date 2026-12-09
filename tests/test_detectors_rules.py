"""Unit tests for deterministic rules, checksums, OCR typo tolerance, and R1-R7 loopholes."""

from __future__ import annotations

import math

import pytest

from pii_redactor.detectors import (
    detect_rule_pii,
    luhn_compute_check_digit,
    luhn_validate,
    shannon_entropy,
    try_normalize_digits,
    verhoeff_compute_check_digit,
    verhoeff_validate,
)
from pii_redactor.detectors.base import slice_word_geometry
from pii_redactor.models import BoundingBox, DetectionType, Polygon, TextLine, WordBox
from pii_redactor.ocr import build_lines


def _make_aadhaar(prefix11: str) -> str:
    return prefix11 + verhoeff_compute_check_digit(prefix11)


def _make_luhn(prefix: str) -> str:
    return prefix + luhn_compute_check_digit(prefix)


def _line_from_tokens(tokens: list[str], y: int = 40) -> TextLine:
    words: list[WordBox] = []
    x = 20
    for tok in tokens:
        w = max(20, len(tok) * 10)
        words.append(
            WordBox(
                text=tok,
                box=BoundingBox(x=x, y=y, width=w, height=20),
                confidence=0.98,
                polygon=((x, y), (x + w, y), (x + w, y + 20), (x, y + 20)),
            )
        )
        x += w + 10
    lines = build_lines(words)
    assert len(lines) == 1
    return lines[0]


def test_verhoeff_and_luhn_math_plus_ratio_guard_r1() -> None:
    aadhaar = _make_aadhaar("23415678901")
    assert verhoeff_validate(aadhaar) is True
    # Flipping last digit invalidates Verhoeff.
    bad_last = str((int(aadhaar[-1]) + 1) % 10)
    assert verhoeff_validate(aadhaar[:-1] + bad_last) is False
    # Leading 0 or 1 is never a valid Aadhaar.
    assert verhoeff_validate(_make_aadhaar("13415678901")) is False

    card = _make_luhn("411111111111111")
    assert luhn_validate(card) is True
    assert luhn_validate(card[:-1] + str((int(card[-1]) + 1) % 10)) is False

    # R1: 1-2 OCR typos pass ratio guard (>= 75%), heavy alpha strings are rejected.
    typo_aadhaar = "2341 5678 9O1" + aadhaar[-1]
    assert try_normalize_digits(typo_aadhaar) == aadhaar
    assert try_normalize_digits("SessionIdO12S") is None
    assert try_normalize_digits("BOI123456789") is None  # 3/12 = 25% typos -> 75% boundary
    assert try_normalize_digits("BOI12S456789") is None  # 4/12 = 33% typos -> rejected


def test_aadhaar_spaced_glued_and_typo_tolerance_emits_single_detection_r3_r5_r7() -> None:
    aadhaar = _make_aadhaar("23456789012")
    spaced = f"{aadhaar[:4]} {aadhaar[4:8]} {aadhaar[8:]}"
    glued = f"{aadhaar[:8]} {aadhaar[8:]}"
    typo = f"{aadhaar[:4]} {aadhaar[4:7]}O {aadhaar[8:]}" if aadhaar[7] == "0" else (
        f"{aadhaar[:4]} {aadhaar[4:8]} {aadhaar[8:11]}"
        + ("O" if aadhaar[11] == "0" else "I" if aadhaar[11] == "1" else aadhaar[11])
    )

    for variant in (spaced, glued, typo):
        line = _line_from_tokens(["Aadhaar:", *variant.split()])
        dets = detect_rule_pii([line])
        assert len(dets) == 1, f"Expected 1 Aadhaar detection for {variant!r}, got {dets}"
        assert dets[0].category == DetectionType.AADHAAR
        assert dets[0].method == "verhoeff"
        # R5: Trailing 10 digits must NOT be double-flagged as PHONE.
        assert all(d.category != DetectionType.PHONE for d in dets)


def test_luhn_rejects_timestamps_and_random_order_ids_r2() -> None:
    # Construct a Luhn-valid 13-digit Unix ms timestamp starting with 17... (non-IIN, ungrouped).
    ts_luhn = _make_luhn("173350000012")
    assert luhn_validate(ts_luhn) is True
    ts_line = _line_from_tokens(["timestamp:", ts_luhn])
    assert detect_rule_pii([ts_line]) == []

    # Ungrouped non-IIN 16-digit order ID (prefix 99...) even if Luhn-valid must NOT trigger.
    order_luhn = _make_luhn("998877665544332")
    assert luhn_validate(order_luhn) is True
    order_line = _line_from_tokens(["Order", "ID:", order_luhn])
    assert detect_rule_pii([order_line]) == []

    # Grouped or IIN-valid Visa/RuPay card DOES trigger.
    visa = _make_luhn("453201511283036")
    visa_grouped = f"{visa[:4]} {visa[4:8]} {visa[8:12]} {visa[12:]}"
    dets = detect_rule_pii([_line_from_tokens(["Card:", *visa_grouped.split()])])
    assert [d.category for d in dets] == [DetectionType.CREDIT_CARD]


def test_pan_email_and_phone_rules_r5_r6() -> None:
    line = _line_from_tokens(
        ["PAN:", "ABCPE1234F", "Mail:", "dev.user@example.org", "Tel:", "+91", "98765", "43210"]
    )
    dets = detect_rule_pii([line])
    categories = {d.category for d in dets}
    assert categories == {DetectionType.PAN, DetectionType.EMAIL, DetectionType.PHONE}

    # R6: PAN allows single OCR typo in middle 4 digits, rejects invalid 4th entity char.
    typo_pan_line = _line_from_tokens(["ABCPE1O34F"])
    assert [d.category for d in detect_rule_pii([typo_pan_line])] == [DetectionType.PAN]

    bad_pan_line = _line_from_tokens(["ABCXE1234F"])  # 'X' not in [ABCFGHLJPT]
    assert detect_rule_pii([bad_pan_line]) == []

    # Date 2026-12-06 or timestamp must not trigger phone.
    date_line = _line_from_tokens(["Date:", "2026-12-06"])
    assert detect_rule_pii([date_line]) == []


def test_api_keys_entropy_and_url_path_exclusions_r4() -> None:
    assert shannon_entropy("") == 0.0
    assert shannon_entropy("aaaa") == pytest.approx(0.0)

    secrets_line = _line_from_tokens(
        [
            "Authorization:",
            "Bearer",
            "tok9a8b7c6d5e4f3g2h1j0",
            "sk-proj-AbCdEf1234567890XyZ",
            "AKIAIOSFODNN7EXAMPLE",
            "API_SECRET=q9W8e7R6t5Y4u3I2o1P0a9S8",
        ]
    )
    dets = detect_rule_pii([secrets_line])
    assert len(dets) == 4
    assert all(d.category == DetectionType.API_KEY for d in dets)

    # Safe URLs, file paths, UUIDs, and CamelCase identifiers must NOT be flagged.
    safe_line = _line_from_tokens(
        [
            "https://example.com/static/chunks/main-a8f92e1b3c1234.js",
            "/home/tanishq/Projects/on-device-pii-redactor/src/pii_redactor/models.py",
            "550e8400-e29b-41d4-a716-446655440000",
            "getElementByIdFromContainer",
        ]
    )
    assert detect_rule_pii([safe_line]) == []


def test_rotated_45_deg_aadhaar_emits_tight_oriented_polygon_r7() -> None:
    aadhaar = _make_aadhaar("23415678901")
    chunks = [aadhaar[:4], aadhaar[4:8], aadhaar[8:]]
    rad = math.radians(-45.0)
    ux, uy = math.cos(rad), math.sin(rad)
    vx, vy = -uy, ux

    words: list[WordBox] = []
    for idx, chunk in enumerate(chunks):
        cx = 200.0 + idx * 55.0 * ux
        cy = 300.0 + idx * 55.0 * uy
        hw, hh = 22.0, 10.0
        corners = (
            (round(cx - hw * ux - hh * vx), round(cy - hw * uy - hh * vy)),
            (round(cx + hw * ux - hh * vx), round(cy + hw * uy - hh * vy)),
            (round(cx + hw * ux + hh * vx), round(cy + hw * uy + hh * vy)),
            (round(cx - hw * ux + hh * vx), round(cy - hw * uy + hh * vy)),
        )
        xs = [p[0] for p in corners]
        ys = [p[1] for p in corners]
        words.append(
            WordBox(
                text=chunk,
                box=BoundingBox(
                    x=min(xs),
                    y=min(ys),
                    width=max(xs) - min(xs),
                    height=max(ys) - min(ys),
                ),
                confidence=0.98,
                polygon=corners,
            )
        )

    lines = build_lines(words)
    assert len(lines) == 1
    dets = detect_rule_pii(lines)
    assert len(dets) == 1
    det = dets[0]
    assert det.category == DetectionType.AADHAAR
    assert det.polygon is not None and len(det.polygon) == 4

    # Oriented polygon height along reading perpendicular must stay tight (~20px),
    # whereas axis-aligned union box height is much larger (~110px).
    p0, p3 = det.polygon[0], det.polygon[3]
    oriented_thickness = math.hypot(p3[0] - p0[0], p3[1] - p0[1])
    assert oriented_thickness < 30.0
    assert det.box.height > 80


def test_env_glued_known_and_generic_keys_slice_value_only() -> None:
    cases = [
        ("API_KEY=ghp_AbCdEf1234567890XyZ12", "API_KEY", "api_key_prefix"),
        ("STRIPE_API_KEY=sk_live_51Habc123def456", "STRIPE_API_KEY", "api_key_prefix"),
        ("GITHUB_CLIENT_SECRET=9a8b7c6d5e4f3g2h", "GITHUB_CLIENT_SECRET", "high_entropy"),
        ("CUSTOM_SECRET=aB3/cD9+eF2gH5jK", "CUSTOM_SECRET", "high_entropy"),
        ("API_SECRET=q9W8e7R6t5Y4u3I2o1P0a9S8", "API_SECRET", "high_entropy"),
    ]
    for env_tok, key_name, expected_method in cases:
        line = _line_from_tokens([env_tok])
        dets = detect_rule_pii([line])
        assert len(dets) == 1, f"Expected 1 detection for {env_tok!r}, got {dets}"
        det = dets[0]
        assert det.category == DetectionType.API_KEY
        assert det.method == expected_method
        # _line_from_tokens starts at x=20 with 10px per character.
        label_end_x = 20 + len(key_name) * 10
        assert det.box.x > label_end_x
        assert det.box.x <= label_end_x + 20
        assert det.box.x2 == 20 + len(env_tok) * 10

    # Bearer token masks strictly the token value, not 'Bearer'.
    bearer_line = _line_from_tokens(["Bearer", "tok9a8b7c6d5e4f3g2h1j0"])
    bearer_dets = detect_rule_pii([bearer_line])
    assert len(bearer_dets) == 1
    assert bearer_dets[0].box == bearer_line.words[1].box

    # URL credentials must NOT trigger false EMAIL detection covering @host.
    url_line = _line_from_tokens(["REDIS_URL=redis://user:pass@host.example.com"])
    assert detect_rule_pii([url_line]) == []


def test_subword_slice_oriented_and_char_polygons() -> None:
    # -45 degree rotated WordBox sliced strictly after 'API_KEY='.
    text = "API_KEY=ghp_1234567890abcdef"
    rad = math.radians(-45.0)
    ux, uy = math.cos(rad), math.sin(rad)
    vx, vy = -uy, ux
    cx, cy, hw, hh = 250.0, 300.0, 140.0, 10.0
    corners: Polygon = (
        (round(cx - hw * ux - hh * vx), round(cy - hw * uy - hh * vy)),
        (round(cx + hw * ux - hh * vx), round(cy + hw * uy - hh * vy)),
        (round(cx + hw * ux + hh * vx), round(cy + hw * uy + hh * vy)),
        (round(cx - hw * ux + hh * vx), round(cy - hw * uy + hh * vy)),
    )
    xs = [pt[0] for pt in corners]
    ys = [pt[1] for pt in corners]
    rot_word = WordBox(
        text=text,
        box=BoundingBox(x=min(xs), y=min(ys), width=max(xs) - min(xs), height=max(ys) - min(ys)),
        confidence=0.98,
        polygon=corners,
    )
    val_box, val_poly = slice_word_geometry(rot_word, len("API_KEY="), len(text))
    assert val_poly is not None and len(val_poly) == 4
    full_us = [pt[0] * ux + pt[1] * uy for pt in corners]
    val_us = [pt[0] * ux + pt[1] * uy for pt in val_poly]
    assert min(val_us) > min(full_us) + 60.0
    assert val_box.width < rot_word.box.width

    # Polygon=None fallback and optional char_polygons precision path.
    plain_word = WordBox(
        text="KEY=SECRET12",
        box=BoundingBox(x=10, y=20, width=120, height=20),
        confidence=0.95,
        polygon=None,
    )
    sub_box, sub_poly = slice_word_geometry(plain_word, 4, 12)
    assert sub_poly is None
    # Key label "KEY" ends around x=40; safety margin stays past it while covering "SECRET12".
    assert 40 < sub_box.x <= 50
    assert sub_box.x2 == 130

    class _CharWordBox(WordBox):
        char_polygons: tuple[Polygon, ...]

    char_polys = tuple(
        ((10 + i * 10, 20), (20 + i * 10, 20), (20 + i * 10, 40), (10 + i * 10, 40))
        for i in range(len("KEY=SECRET12"))
    )
    char_word = _CharWordBox(
        text="KEY=SECRET12",
        box=BoundingBox(x=10, y=20, width=120, height=20),
        confidence=0.99,
        polygon=((10, 20), (130, 20), (130, 40), (10, 40)),
        char_polygons=char_polys,
    )
    c_box, c_poly = slice_word_geometry(char_word, 4, 12)
    assert c_box == BoundingBox(x=50, y=20, width=80, height=20)
    assert c_poly == ((50, 20), (130, 20), (130, 40), (50, 40))
