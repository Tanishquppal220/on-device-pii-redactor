"""Disjoint synthetic Indian/UI screenshot + OCR box + BIO label generator for LayoutLMv3."""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

from PIL import Image, ImageDraw, ImageFont

SplitName = Literal["train", "val", "test_holdout"]

CANONICAL_LABELS: tuple[str, ...] = (
    "O",
    "B-PERSON",
    "I-PERSON",
    "B-ADDRESS",
    "I-ADDRESS",
    "B-ORG",
    "I-ORG",
    "B-SECRET",
    "I-SECRET",
)
LABEL2ID: dict[str, int] = {label: idx for idx, label in enumerate(CANONICAL_LABELS)}
ID2LABEL: dict[int, str] = {idx: label for idx, label in enumerate(CANONICAL_LABELS)}


@dataclass(frozen=True, slots=True)
class EntityPool:
    """Split-isolated synthetic vocabulary to prevent train/benchmark leakage."""

    first_names: tuple[str, ...]
    last_names: tuple[str, ...]
    streets: tuple[str, ...]
    cities_pins: tuple[str, ...]
    orgs: tuple[str, ...]
    secrets: tuple[str, ...]


# Strictly disjoint entity pools across train, val, and test_holdout (L-FT4).
SPLIT_POOLS: dict[SplitName, EntityPool] = {
    "train": EntityPool(
        first_names=(
            "Aarav", "Priya", "Rohan", "Neha", "Vikram", "Ananya",
            "Karthik", "Sneha", "Siddharth", "Divya", "Aditya", "Pooja",
        ),
        last_names=(
            "Sharma", "Deshmukh", "Nair", "Kulkarni", "Mehta", "Iyer",
            "Patel", "Verma", "Joshi", "Rao", "Gupta", "Bhat",
        ),
        streets=(
            "Flat 402, 12th Main Indiranagar",
            "Plot 18, Sector 21 Nerul",
            "24 MG Road, Camp Area",
            "7B Park Street, Ballygunge",
            "108 Jubilee Hills Road No 5",
            "33 Anna Nagar West Extension",
        ),
        cities_pins=(
            "Bengaluru 560038",
            "Navi Mumbai 400706",
            "Pune 411001",
            "Kolkata 700019",
            "Hyderabad 500033",
            "Chennai 600040",
        ),
        orgs=(
            "IndusPay Technologies",
            "Deccan FinServe Pvt Ltd",
            "Sahyadri Cloud Systems",
            "Narmada Microfinance",
            "Kaveri Retail Bank",
            "Vindhya Logistics",
        ),
        secrets=(
            "xK9#mP2qL8vR",
            "Tr4!nSet_9021",
            "bN7$wQ3zK1pM",
            "zV8@cR5nJ4yT",
            "qW2%hD9sF6gL",
            "mP4^jK7xN2bC",
        ),
    ),
    "val": EntityPool(
        first_names=("Harsh", "Meera", "Nikhil", "Kavya", "Pranav", "Ritika"),
        last_names=("Kapoor", "Menon", "Choudhary", "Agarwal", "Pillai", "Kamble"),
        streets=(
            "B-14 Koramangala 4th Block",
            "89 Civil Lines, Mall Road",
            "12 Boat Club Road, RA Puram",
        ),
        cities_pins=("Jaipur 302006", "Lucknow 226001", "Kochi 682016"),
        orgs=("Satpura Capital", "Godavari Digital", "Malabar Payments"),
        secrets=("vL5!tG8yH3wN", "pQ9#rM2xZ6cV", "dF4$kB7jS1nM"),
    ),
    "test_holdout": EntityPool(
        first_names=("Ishaan", "Tanvi", "Saurabh", "Aishwarya", "Gaurav", "Nandini"),
        last_names=("Malhotra", "Sengupta", "Kulkarni-Rao", "Bansal", "Hegde", "Chatterjee"),
        streets=(
            "504 Hiranandani Gardens, Powai",
            "19 Banjara Hills, Road 12",
            "42 Salt Lake Sector V",
        ),
        cities_pins=("Mumbai 400076", "Ahmedabad 380015", "Chandigarh 160017"),
        orgs=("Brahmaputra Bancorp", "Konkan FinTech", "Nilgiri Health Systems"),
        secrets=("hN6@yT3wP9mZ", "cX8!vB2nM5qK", "rT3$fG7jL1pW"),
    ),
}

_UI_FILLERS: tuple[str, ...] = (
    "Dashboard",
    "Settings",
    "Profile",
    "Overview",
    "Submit",
    "Cancel",
    "Verified",
    "Active",
    "Updated",
    "Today",
)


@dataclass(frozen=True, slots=True)
class LayoutSample:
    """Single multimodal training/evaluation record for LayoutLMv3."""

    sample_id: str
    split: SplitName
    image_path: str
    words: list[str]
    bboxes: list[list[int]]
    ner_tags: list[int]
    theme: str


def _clamp_1000(val: float) -> int:
    return max(0, min(1000, round(val)))


def _normalize_box_1000(
    x1: float, y1: float, x2: float, y2: float, img_w: int, img_h: int
) -> list[int]:
    nx1 = _clamp_1000(x1 * 1000.0 / img_w)
    ny1 = _clamp_1000(y1 * 1000.0 / img_h)
    nx2 = max(nx1 + 1, _clamp_1000(x2 * 1000.0 / img_w))
    ny2 = max(ny1 + 1, _clamp_1000(y2 * 1000.0 / img_h))
    return [nx1, ny1, min(1000, nx2), min(1000, ny2)]


def _bio_words(entity_text: str, entity_type: str) -> list[tuple[str, str]]:
    tokens = [tok for tok in entity_text.split() if tok]
    if not tokens:
        return []
    tagged: list[tuple[str, str]] = [(tokens[0], f"B-{entity_type}")]
    for tok in tokens[1:]:
        tagged.append((tok, f"I-{entity_type}"))
    return tagged


def _outside_words(text: str) -> list[tuple[str, str]]:
    return [(tok, "O") for tok in text.split() if tok]


def _draw_token_row(
    draw: ImageDraw.ImageDraw,
    tokens: list[tuple[str, str]],
    x: int,
    y: int,
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
    color: tuple[int, int, int],
    img_w: int,
    img_h: int,
    out_words: list[str],
    out_boxes: list[tuple[float, float, float, float]],
    out_tags: list[int],
    gap: int = 8,
) -> int:
    """Draw tagged tokens left-to-right and record pixel boxes."""
    cursor_x = x
    for word, tag in tokens:
        bbox = draw.textbbox((cursor_x, y), word, font=font)
        w = max(4, bbox[2] - bbox[0])
        if cursor_x + w >= img_w - 16:
            break
        draw.text((cursor_x, y), word, fill=color, font=font)
        x1 = float(max(0, bbox[0] - 1))
        y1 = float(max(0, bbox[1] - 1))
        x2 = float(min(img_w, bbox[2] + 1))
        y2 = float(min(img_h, bbox[3] + 1))
        out_words.append(word)
        out_boxes.append((x1, y1, x2, y2))
        out_tags.append(LABEL2ID[tag])
        cursor_x = int(x2) + gap
    return cursor_x


def _rotate_boxes(
    boxes: list[tuple[float, float, float, float]],
    angle_deg: float,
    img_w: int,
    img_h: int,
) -> list[tuple[float, float, float, float]]:
    """Transform pixel boxes to match PIL Image.rotate(angle_deg, expand=False)."""
    if abs(angle_deg) < 1e-3:
        return boxes
    cx, cy = img_w / 2.0, img_h / 2.0
    # PIL rotates counter-clockwise on screen (+y down) -> angle in screen math is -angle_deg.
    rad = math.radians(-angle_deg)
    cos_a = math.cos(rad)
    sin_a = math.sin(rad)

    rotated: list[tuple[float, float, float, float]] = []
    for x1, y1, x2, y2 in boxes:
        corners = ((x1, y1), (x2, y1), (x2, y2), (x1, y2))
        rxs = [cx + (px - cx) * cos_a - (py - cy) * sin_a for px, py in corners]
        rys = [cy + (px - cx) * sin_a + (py - cy) * cos_a for px, py in corners]
        rotated.append(
            (
                max(0.0, min(rxs)),
                max(0.0, min(rys)),
                min(float(img_w), max(rxs)),
                min(float(img_h), max(rys)),
            )
        )
    return rotated


def generate_layout_sample(
    rng: random.Random,
    split: SplitName,
    sample_idx: int,
    output_dir: Path,
) -> LayoutSample:
    """Render one synthetic UI screenshot with word boxes and BIO labels."""
    pool = SPLIT_POOLS[split]
    img_w, img_h = rng.choice([(820, 520), (900, 600), (760, 480)])
    dark_mode = rng.random() < 0.45
    bg = (22, 26, 33) if dark_mode else (246, 248, 251)
    card_bg = (34, 40, 50) if dark_mode else (255, 255, 255)
    fg = (232, 236, 242) if dark_mode else (25, 32, 44)
    muted = (150, 160, 175) if dark_mode else (100, 112, 128)
    border = (60, 70, 85) if dark_mode else (210, 218, 228)

    img = Image.new("RGB", (img_w, img_h), bg)
    draw = ImageDraw.Draw(img)
    font_size = rng.choice([18, 20, 22])
    font = ImageFont.load_default(size=font_size)
    small_font = ImageFont.load_default(size=max(14, font_size - 4))

    person = f"{rng.choice(pool.first_names)} {rng.choice(pool.last_names)}"
    street = rng.choice(pool.streets)
    city_pin = rng.choice(pool.cities_pins)
    org = rng.choice(pool.orgs)
    secret = rng.choice(pool.secrets)
    filler_a, filler_b = rng.sample(_UI_FILLERS, 2)

    template = rng.choice(["kyc_card", "bank_table", "dev_settings", "support_chat"])
    words: list[str] = []
    raw_boxes: list[tuple[float, float, float, float]] = []
    tags: list[int] = []

    # Draw subtle UI card chrome.
    draw.rounded_rectangle(
        (36, 36, img_w - 36, img_h - 36), radius=10, fill=card_bg, outline=border
    )

    if template == "kyc_card":
        _draw_token_row(
            draw, _outside_words(f"KYC {filler_a}"), 60, 58, small_font, muted,
            img_w, img_h, words, raw_boxes, tags,
        )
        _draw_token_row(
            draw, _bio_words(person, "PERSON"), 60, 105, font, fg,
            img_w, img_h, words, raw_boxes, tags,
        )
        # Multi-line unlabeled address block (layout-dependent PII).
        _draw_token_row(
            draw, _bio_words(street, "ADDRESS"), 60, 155, font, fg,
            img_w, img_h, words, raw_boxes, tags,
        )
        _draw_token_row(
            draw, _bio_words(city_pin, "ADDRESS"), 60, 192, font, fg,
            img_w, img_h, words, raw_boxes, tags,
        )
        _draw_token_row(
            draw, _outside_words("Employer:") + _bio_words(org, "ORG"), 60, 250, font, fg,
            img_w, img_h, words, raw_boxes, tags,
        )
        _draw_token_row(
            draw, _outside_words(f"{filler_b} Status: Verified"), 60, 310, small_font, muted,
            img_w, img_h, words, raw_boxes, tags,
        )
    elif template == "bank_table":
        # Table headers far above cell values.
        _draw_token_row(
            draw, _outside_words("Beneficiary"), 60, 68, small_font, muted,
            img_w, img_h, words, raw_boxes, tags,
        )
        _draw_token_row(
            draw, _outside_words("Bank"), 300, 68, small_font, muted,
            img_w, img_h, words, raw_boxes, tags,
        )
        _draw_token_row(
            draw, _outside_words("Branch"), 520, 68, small_font, muted,
            img_w, img_h, words, raw_boxes, tags,
        )
        draw.line((55, 100, img_w - 55, 100), fill=border, width=1)
        _draw_token_row(
            draw, _bio_words(person, "PERSON"), 60, 125, font, fg,
            img_w, img_h, words, raw_boxes, tags,
        )
        _draw_token_row(
            draw, _bio_words(org, "ORG"), 300, 125, font, fg,
            img_w, img_h, words, raw_boxes, tags,
        )
        _draw_token_row(
            draw, _bio_words(city_pin, "ADDRESS"), 520, 125, font, fg,
            img_w, img_h, words, raw_boxes, tags,
        )
        _draw_token_row(
            draw, _outside_words(f"Order #{rng.randint(100000, 999999)}"), 60, 195, small_font,
            muted, img_w, img_h, words, raw_boxes, tags,
        )
    elif template == "dev_settings":
        # Icon-like marker instead of text label for unlabeled secret value.
        _draw_token_row(
            draw, _outside_words(f"Workspace {filler_a}"), 60, 62, small_font, muted,
            img_w, img_h, words, raw_boxes, tags,
        )
        _draw_token_row(
            draw, _outside_words("Owner:") + _bio_words(person, "PERSON"), 60, 115, font, fg,
            img_w, img_h, words, raw_boxes, tags,
        )
        _draw_token_row(
            draw, _outside_words("Organization:") + _bio_words(org, "ORG"), 60, 165, font, fg,
            img_w, img_h, words, raw_boxes, tags,
        )
        draw.rectangle((58, 220, 380, 262), outline=border, width=2)
        _draw_token_row(
            draw, _outside_words("[*]") + _bio_words(secret, "SECRET"), 70, 230, font, fg,
            img_w, img_h, words, raw_boxes, tags,
        )
        _draw_token_row(
            draw, _outside_words(f"{filler_b}"), 60, 300, small_font, muted,
            img_w, img_h, words, raw_boxes, tags,
        )
    else:
        # Support chat message layout.
        _draw_token_row(
            draw, _outside_words("Support Ticket #4821"), 60, 60, small_font, muted,
            img_w, img_h, words, raw_boxes, tags,
        )
        _draw_token_row(
            draw,
            _outside_words("Hi, I am") + _bio_words(person, "PERSON") + _outside_words("from"),
            60, 118, font, fg, img_w, img_h, words, raw_boxes, tags,
        )
        _draw_token_row(
            draw, _bio_words(org, "ORG") + _outside_words("located at"), 60, 160, font, fg,
            img_w, img_h, words, raw_boxes, tags,
        )
        _draw_token_row(
            draw, _bio_words(f"{street}, {city_pin}", "ADDRESS"), 60, 202, font, fg,
            img_w, img_h, words, raw_boxes, tags,
        )
        _draw_token_row(
            draw, _outside_words("Temp") + _bio_words(secret, "SECRET"), 60, 252, font, fg,
            img_w, img_h, words, raw_boxes, tags,
        )

    skew_deg = rng.uniform(-5.0, 5.0) if rng.random() < 0.4 else 0.0
    if abs(skew_deg) >= 0.5:
        img = img.rotate(skew_deg, expand=False, fillcolor=bg)
        raw_boxes = _rotate_boxes(raw_boxes, skew_deg, img_w, img_h)

    rel_img = Path("images") / split / f"{split}_{sample_idx:05d}.png"
    out_img_path = output_dir / rel_img
    out_img_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_img_path, format="PNG")

    norm_boxes = [_normalize_box_1000(x1, y1, x2, y2, img_w, img_h) for x1, y1, x2, y2 in raw_boxes]
    return LayoutSample(
        sample_id=f"{split}_{sample_idx:05d}",
        split=split,
        image_path=str(rel_img),
        words=words,
        bboxes=norm_boxes,
        ner_tags=tags,
        theme="dark" if dark_mode else "light",
    )


def generate_corpus(
    output_dir: Path,
    *,
    train_count: int = 300,
    val_count: int = 60,
    holdout_count: int = 60,
    seed: int = 42,
) -> dict[SplitName, Path]:
    """Generate disjoint train, val, and test_holdout JSONL manifests and PNGs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    split_specs: tuple[tuple[SplitName, int, int], ...] = (
        ("train", train_count, seed),
        ("val", val_count, seed + 10_000),
        ("test_holdout", holdout_count, seed + 20_000),
    )

    manifests: dict[SplitName, Path] = {}
    for split, count, split_seed in split_specs:
        rng = random.Random(split_seed)
        manifest_path = output_dir / f"{split}.jsonl"
        with manifest_path.open("w", encoding="utf-8") as fh:
            for idx in range(count):
                sample = generate_layout_sample(rng, split, idx, output_dir)
                fh.write(json.dumps(asdict(sample)) + "\n")
        manifests[split] = manifest_path
    return manifests


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate disjoint synthetic LayoutLMv3 PII data.")
    parser.add_argument("--out", type=Path, default=Path("data/synthetic_layout"))
    parser.add_argument("--train", type=int, default=300)
    parser.add_argument("--val", type=int, default=60)
    parser.add_argument("--holdout", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    manifests = generate_corpus(
        args.out,
        train_count=args.train,
        val_count=args.val,
        holdout_count=args.holdout,
        seed=args.seed,
    )
    for split, path in manifests.items():
        print(f"Generated {split}: {path}")


if __name__ == "__main__":
    main()
