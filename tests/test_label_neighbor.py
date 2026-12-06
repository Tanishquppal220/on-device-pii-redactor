"""Unit tests for spatial Label-Neighbor secret detection and L-N1..L-N5 loopholes."""

from __future__ import annotations

import math

from pii_redactor.detectors import detect_label_neighbors
from pii_redactor.models import BoundingBox, DetectionType, WordBox
from pii_redactor.ocr import build_lines


def _wb(text: str, x: int, y: int, w: int | None = None, h: int = 20) -> WordBox:
    width = w if w is not None else max(24, len(text) * 9)
    return WordBox(
        text=text,
        box=BoundingBox(x=x, y=y, width=width, height=h),
        confidence=0.98,
        polygon=((x, y), (x + width, y), (x + width, y + h), (x, y + h)),
    )


def _rot_wb(text: str, cx: float, cy: float, w: float, h: float, deg: float) -> WordBox:
    rad = math.radians(deg)
    ux, uy = math.cos(rad), math.sin(rad)
    vx, vy = -uy, ux
    hw, hh = w / 2.0, h / 2.0
    corners = (
        (round(cx - hw * ux - hh * vx), round(cy - hw * uy - hh * vy)),
        (round(cx + hw * ux - hh * vx), round(cy + hw * uy - hh * vy)),
        (round(cx + hw * ux + hh * vx), round(cy + hw * uy + hh * vy)),
        (round(cx - hw * ux + hh * vx), round(cy - hw * uy + hh * vy)),
    )
    xs = [p[0] for p in corners]
    ys = [p[1] for p in corners]
    return WordBox(
        text=text,
        box=BoundingBox(
            x=min(xs), y=min(ys), width=max(xs) - min(xs), height=max(ys) - min(ys)
        ),
        confidence=0.97,
        polygon=corners,
    )


def test_inline_right_and_stacked_below_neighbors() -> None:
    # Inline: "Password:" -> "hunter2_demo!" (must NOT mask "Password:" label)
    # Stacked below: "CVV" at y=100 -> "482" at y=132
    words = [
        _wb("Password:", x=20, y=30, w=80),
        _wb("hunter2_demo!", x=120, y=30, w=110),
        _wb("CVV", x=20, y=100, w=36),
        _wb("482", x=22, y=132, w=34),
    ]
    lines = build_lines(words)
    dets = detect_label_neighbors(lines)
    assert len(dets) == 2

    by_cat = {d.category: d for d in dets}
    assert by_cat[DetectionType.PASSWORD].box == BoundingBox(x=120, y=30, width=110, height=20)
    assert by_cat[DetectionType.CVV].box == BoundingBox(x=22, y=132, width=34, height=20)


def test_multiword_label_and_glued_inline_l_n2_l_n3() -> None:
    words = [
        _wb("API", x=20, y=30, w=32),
        _wb("Key:", x=58, y=30, w=40),
        _wb("tok_demo_998877", x=115, y=30, w=130),
        _wb("PIN:8492", x=20, y=90, w=85),
    ]
    lines = build_lines(words)
    dets = detect_label_neighbors(lines)
    assert len(dets) == 2

    cats = {d.category: d for d in dets}
    assert cats[DetectionType.API_KEY].box == BoundingBox(x=115, y=30, width=130, height=20)
    assert cats[DetectionType.PIN].method == "label_neighbor_inline"
    assert cats[DetectionType.PIN].box == BoundingBox(x=20, y=90, width=85, height=20)


def test_ignores_ui_action_phrases_help_sentences_and_placeholders_l_n1_l_n4() -> None:
    words = [
        # UI links/buttons
        _wb("Forgot", x=20, y=20, w=55),
        _wb("password?", x=82, y=20, w=85),
        _wb("Reset", x=20, y=60, w=48),
        _wb("Password", x=74, y=60, w=78),
        _wb("Submit", x=180, y=60, w=60),
        # Help prose
        _wb("Password", x=20, y=100, w=78),
        _wb("must", x=104, y=100, w=40),
        _wb("be", x=150, y=100, w=22),
        _wb("8", x=178, y=100, w=16),
        _wb("characters", x=200, y=100, w=85),
        # Empty input with placeholder below & next form label
        _wb("PIN:", x=20, y=150, w=38),
        _wb("Enter", x=20, y=182, w=45),
        _wb("your", x=70, y=182, w=38),
        # Empty Password: immediately left of CVV: 482 must NOT steal 482 for Password
        _wb("Password:", x=20, y=240, w=80),
        _wb("CVV:", x=140, y=240, w=42),
        _wb("482", x=195, y=240, w=34),
    ]
    lines = build_lines(words)
    dets = detect_label_neighbors(lines)
    # Only CVV 482 should be detected!
    assert len(dets) == 1
    assert dets[0].category == DetectionType.CVV
    assert dets[0].box == BoundingBox(x=195, y=240, width=34, height=20)


def test_rotated_45_and_180_deg_label_neighbors_l_n5() -> None:
    # -45 degree tilted inline Password: Secret99
    rad = math.radians(-45.0)
    ux, uy = math.cos(rad), math.sin(rad)
    lbl = _rot_wb("Password:", cx=200.0, cy=300.0, w=80.0, h=20.0, deg=-45.0)
    val = _rot_wb(
        "Secret99!",
        cx=200.0 + 100.0 * ux,
        cy=300.0 + 100.0 * uy,
        w=80.0,
        h=20.0,
        deg=-45.0,
    )

    # 180 degree upside-down stacked OTP (label at y=500, value "above" visually at y=468)
    otp_lbl = _rot_wb("OTP:", cx=400.0, cy=500.0, w=50.0, h=20.0, deg=180.0)
    otp_val = _rot_wb("739104", cx=400.0, cy=468.0, w=65.0, h=20.0, deg=180.0)

    lines = build_lines([lbl, val, otp_lbl, otp_val])
    dets = detect_label_neighbors(lines)
    assert len(dets) == 2

    by_cat = {d.category: d for d in dets}
    assert by_cat[DetectionType.PASSWORD].box == val.box
    assert by_cat[DetectionType.PASSWORD].polygon == val.polygon
    assert by_cat[DetectionType.PIN].box == otp_val.box
