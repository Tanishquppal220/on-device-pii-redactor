"""Unit tests for spatial Label-Neighbor secret detection and L-N1..L-N5 loopholes."""

from __future__ import annotations

import math

from PIL import ImageFont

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
    # "PIN:8492" (x=20, w=85) must mask only "8492" (+ safety margin), leaving "PIN" unmasked.
    assert cats[DetectionType.PIN].box.x > 52
    assert cats[DetectionType.PIN].box.x <= 62
    assert cats[DetectionType.PIN].box.x2 == 105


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


def test_env_glued_keys_slice_strictly_value_and_preserve_labels() -> None:
    cases: list[tuple[str, str, DetectionType]] = [
        (
            "GITHUB_CLIENT_SECRET=ghs_demoSecretValue99",
            "GITHUB_CLIENT_SECRET",
            DetectionType.API_KEY,
        ),
        ("DB_PASSWORD=s3cr3tDbPass!", "DB_PASSWORD", DetectionType.PASSWORD),
        ("DB_PASS=demoPass99", "DB_PASS", DetectionType.PASSWORD),
        ("ADMIN_PWD=rootPwd88", "ADMIN_PWD", DetectionType.PASSWORD),
        ("ATM_PIN=4921", "ATM_PIN", DetectionType.PIN),
        ("CARD_CVV=837", "CARD_CVV", DetectionType.CVV),
        ("STRIPE_API_KEY=sk_live_demo998877665544", "STRIPE_API_KEY", DetectionType.API_KEY),
        ("AWS_ACCESS_KEY_ID=AKIAIOSFODNN7EXAMPLE", "AWS_ACCESS_KEY_ID", DetectionType.API_KEY),
        ("SSH_PRIVATE_KEY_B64=LS0tLS1CRUdJTi", "SSH_PRIVATE_KEY_B64", DetectionType.API_KEY),
        ("OAUTH_AUTH_TOKEN=tok_auth_demo_1234", "OAUTH_AUTH_TOKEN", DetectionType.API_KEY),
        (
            "SENTRY_DSN=https://abc123@o123.ingest.sentry.io/456",
            "SENTRY_DSN",
            DetectionType.API_KEY,
        ),
        ("SERVICE_CREDENTIAL=cred_998877", "SERVICE_CREDENTIAL", DetectionType.API_KEY),
        ("Password:secret", "Password", DetectionType.PASSWORD),
        ('API_SECRET="quoted_val_99"', "API_SECRET", DetectionType.API_KEY),
    ]

    for idx, (raw, key_label, expected_cat) in enumerate(cases):
        word = _wb(raw, x=20, y=30 + idx * 35, w=len(raw) * 10)
        lines = build_lines([word])
        dets = detect_label_neighbors(lines)
        assert len(dets) == 1, f"Expected 1 detection for {raw!r}, got {dets}"
        det = dets[0]
        assert det.category == expected_cat
        assert det.method == "label_neighbor_inline"

        label_end_x = word.box.x + len(key_label) * 10
        assert det.box.x > label_end_x
        assert det.box.x2 <= word.box.x2


def test_env_url_creds_masks_only_password_never_public_host() -> None:
    cases = [
        ("REDIS_URL=redis://user:pass@host", "pass"),
        ("postgres://user:secretpass@host", "secretpass"),
        ("DB_DSN=postgres://admin:p4ssw0rd@db.example.org:5432/app", "p4ssw0rd"),
    ]
    for idx, (raw, secret_pw) in enumerate(cases):
        word = _wb(raw, x=20, y=30 + idx * 40, w=len(raw) * 10)
        lines = build_lines([word])
        dets = detect_label_neighbors(lines)
        assert len(dets) == 1, f"Expected 1 URL-cred detection for {raw!r}, got {dets}"
        det = dets[0]
        assert det.category == DetectionType.PASSWORD
        assert det.method == "label_neighbor_inline"

        pw_start_char = raw.index(secret_pw)
        at_char = raw.index("@")
        scheme_end_x = word.box.x + (raw.index("://") + 3) * 10
        pw_start_x = word.box.x + pw_start_char * 10
        host_start_x = word.box.x + (at_char + 1) * 10
        assert scheme_end_x < det.box.x <= pw_start_x
        assert det.box.x2 < host_start_x
        # Key prefix and public host stay outside the mask box.
        assert det.box.x > word.box.x
        assert det.box.x2 < word.box.x2


def test_env_proportional_font_aws_key_and_db_password_no_leak() -> None:
    font = ImageFont.load_default(size=22)
    samples = [
        ("AWS_ACCESS_KEY_ID=AKIAIOSFODNN7EXAMPLE", "AWS_ACCESS_KEY_ID", DetectionType.API_KEY),
        (
            "GITHUB_CLIENT_SECRET=ghp_1234567890abcdef",
            "GITHUB_CLIENT_SECRET",
            DetectionType.API_KEY,
        ),
        ("DB_PASSWORD=s3cr3tDbPass!", "DB_PASSWORD", DetectionType.PASSWORD),
        ("STRIPE_API_KEY=sk_live_51Habc123def456", "STRIPE_API_KEY", DetectionType.API_KEY),
    ]
    for idx, (raw, key_name, expected_cat) in enumerate(samples):
        total_w = round(font.getlength(raw))
        eq_idx = raw.index("=")
        real_label_end_x = 20 + font.getlength(key_name)
        real_val_start_x = 20 + font.getlength(raw[: eq_idx + 1])

        word = _wb(raw, x=20, y=30 + idx * 40, w=total_w, h=24)
        lines = build_lines([word])
        dets = detect_label_neighbors(lines)
        assert len(dets) == 1
        det = dets[0]
        assert det.category == expected_cat
        # Must cover the first secret glyph cleanly (no leaked 'AKIA...' prefix)
        # while staying past the key label itself.
        assert det.box.x <= real_val_start_x + 1.0
        assert det.box.x > real_label_end_x - 2.0
        assert det.box.x2 == word.box.x2


def test_env_ignores_empty_and_placeholder_values() -> None:
    placeholder_tokens = [
        "GITHUB_CLIENT_SECRET=<YOUR_KEY>",
        "DB_PASSWORD=changeme",
        "API_TOKEN=null",
        "ENABLE_AUTH_TOKEN=true",
        "USE_PRIVATE_KEY=false",
        "REDIS_HOST_KEY=localhost",
        "EMPTY_SECRET=",
        'QUOTED_EMPTY_PASSWORD=""',
        "REDIS_URL=redis://user:<YOUR_PASSWORD>@host",
    ]
    words = [
        _wb(tok, x=20, y=20 + idx * 35, w=len(tok) * 10)
        for idx, tok in enumerate(placeholder_tokens)
    ]
    lines = build_lines(words)
    assert detect_label_neighbors(lines) == []
