"""Adapters normalizing public Hugging Face PII datasets into LayoutLMv3 BIO format."""

from __future__ import annotations

import random
import re
from collections.abc import Mapping, Sequence
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from training.generate_layout_corpus import LABEL2ID

_WORD_SPAN_RE = re.compile(r"\S+")

_ENTITY_ALIAS_MAP: dict[str, str] = {
    # PERSON
    "person": "PERSON",
    "per": "PERSON",
    "name": "PERSON",
    "full_name": "PERSON",
    "fullname": "PERSON",
    "firstname": "PERSON",
    "lastname": "PERSON",
    "middlename": "PERSON",
    "givenname": "PERSON",
    "surname": "PERSON",
    "username": "PERSON",
    # ADDRESS
    "address": "ADDRESS",
    "street": "ADDRESS",
    "streetaddress": "ADDRESS",
    "secondaryaddress": "ADDRESS",
    "buildingnumber": "ADDRESS",
    "city": "ADDRESS",
    "state": "ADDRESS",
    "county": "ADDRESS",
    "zipcode": "ADDRESS",
    "postcode": "ADDRESS",
    "postalcode": "ADDRESS",
    "location": "ADDRESS",
    "loc": "ADDRESS",
    "gpe": "ADDRESS",
    # ORG
    "org": "ORG",
    "organization": "ORG",
    "company": "ORG",
    "companyname": "ORG",
    "employer": "ORG",
    # SECRET
    "password": "SECRET",
    "pass": "SECRET",
    "pin": "SECRET",
    "cvv": "SECRET",
    "cvc": "SECRET",
    "api_key": "SECRET",
    "apikey": "SECRET",
    "secret": "SECRET",
    "token": "SECRET",
    "access_token": "SECRET",
}


def normalize_entity_label(raw_label: str) -> str | None:
    """Map an external dataset tag (with optional BIO prefix) to canonical entity name."""
    cleaned = raw_label.strip()
    if not cleaned or cleaned.upper() == "O":
        return None
    if len(cleaned) > 2 and cleaned[1] == "-" and cleaned[0].upper() in ("B", "I"):
        cleaned = cleaned[2:]
    key = cleaned.lower().replace("-", "_").replace(" ", "_")
    return _ENTITY_ALIAS_MAP.get(key)


def _clamp_box_1000(box: Sequence[float], img_w: int, img_h: int) -> list[int] | None:
    if len(box) != 4 or img_w <= 0 or img_h <= 0:
        return None
    x1, y1, x2, y2 = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
    # Heuristic: if all coordinates are already <= 1000 and image is larger, or if normalized 0..1.
    if max(x1, y1, x2, y2) <= 1.0:
        x1, x2 = x1 * 1000.0, x2 * 1000.0
        y1, y2 = y1 * 1000.0, y2 * 1000.0
    elif max(x2, y2) > 1000.0 or (img_w > 1000 or img_h > 1000):
        x1, x2 = x1 * 1000.0 / img_w, x2 * 1000.0 / img_w
        y1, y2 = y1 * 1000.0 / img_h, y2 * 1000.0 / img_h

    nx1 = max(0, min(999, round(x1)))
    ny1 = max(0, min(999, round(y1)))
    nx2 = max(nx1 + 1, min(1000, round(x2)))
    ny2 = max(ny1 + 1, min(1000, round(y2)))
    return [nx1, ny1, nx2, ny2]


def _render_tagged_words_to_ui(
    tagged_words: Sequence[tuple[str, int]],
    rng: random.Random,
) -> tuple[Image.Image, list[str], list[list[int]], list[int]] | None:
    """Render (word, label_id) pairs wrapped onto a clean UI card PNG with [0..1000] boxes."""
    if not tagged_words:
        return None

    img_w, img_h = 840, 560
    dark_mode = rng.random() < 0.4
    bg = (24, 28, 36) if dark_mode else (246, 248, 252)
    card_bg = (36, 42, 54) if dark_mode else (255, 255, 255)
    fg = (232, 236, 244) if dark_mode else (24, 30, 42)
    border = (64, 74, 92) if dark_mode else (210, 216, 226)

    img = Image.new("RGB", (img_w, img_h), bg)
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle(
        (30, 30, img_w - 30, img_h - 30), radius=10, fill=card_bg, outline=border
    )
    font = ImageFont.load_default(size=rng.choice([17, 19, 21]))

    x_start, x_max = 56, img_w - 56
    y_cursor, y_max = 60, img_h - 56
    line_step = 32

    out_words: list[str] = []
    out_boxes: list[list[int]] = []
    out_tags: list[int] = []

    x_cursor = x_start
    for word, tag_id in tagged_words:
        bbox = draw.textbbox((x_cursor, y_cursor), word, font=font)
        word_w = max(4, bbox[2] - bbox[0])
        if x_cursor + word_w > x_max:
            x_cursor = x_start
            y_cursor += line_step
            if y_cursor + line_step > y_max:
                break
            bbox = draw.textbbox((x_cursor, y_cursor), word, font=font)

        draw.text((x_cursor, y_cursor), word, fill=fg, font=font)
        x1 = max(0, bbox[0] - 1)
        y1 = max(0, bbox[1] - 1)
        x2 = min(img_w, bbox[2] + 1)
        y2 = min(img_h, bbox[3] + 1)
        norm_box = [
            max(0, min(999, round(x1 * 1000.0 / img_w))),
            max(0, min(999, round(y1 * 1000.0 / img_h))),
            max(1, min(1000, round(x2 * 1000.0 / img_w))),
            max(1, min(1000, round(y2 * 1000.0 / img_h))),
        ]
        if norm_box[2] <= norm_box[0]:
            norm_box[2] = min(1000, norm_box[0] + 1)
        if norm_box[3] <= norm_box[1]:
            norm_box[3] = min(1000, norm_box[1] + 1)

        out_words.append(word)
        out_boxes.append(norm_box)
        out_tags.append(tag_id)
        x_cursor = round(x2) + 8

    if not out_words:
        return None
    return (img, out_words, out_boxes, out_tags)


def render_text_spans_to_layout_sample(
    source_text: str,
    privacy_mask: Sequence[Mapping[str, Any]],
    *,
    rng: random.Random,
    max_words: int = 120,
) -> dict[str, Any] | None:
    """Convert an ai4privacy-style text+span record into a rendered LayoutLMv3 sample."""
    if not source_text or not source_text.strip():
        return None

    spans: list[tuple[int, int, str]] = []
    for entry in privacy_mask:
        raw_lbl = str(entry.get("label", ""))
        canonical = normalize_entity_label(raw_lbl)
        if canonical is None:
            continue
        start = int(entry.get("start", -1))
        end = int(entry.get("end", -1))
        if 0 <= start < end <= len(source_text):
            spans.append((start, end, canonical))
    spans.sort(key=lambda s: s[0])

    tagged_words: list[tuple[str, int]] = []
    prev_span_idx: int | None = None
    prev_entity: str | None = None

    for tok_match in _WORD_SPAN_RE.finditer(source_text):
        if len(tagged_words) >= max_words:
            break
        w_start, w_end = tok_match.span()
        word_text = tok_match.group(0)

        matched_idx: int | None = None
        matched_entity: str | None = None
        for idx, (s_start, s_end, ent) in enumerate(spans):
            if s_start < w_end and s_end > w_start:
                matched_idx = idx
                matched_entity = ent
                break

        if matched_entity is None:
            tag_id = LABEL2ID["O"]
            prev_span_idx = None
            prev_entity = None
        else:
            is_continuation = matched_idx == prev_span_idx and matched_entity == prev_entity
            prefix = "I" if is_continuation else "B"
            tag_id = LABEL2ID[f"{prefix}-{matched_entity}"]
            prev_span_idx = matched_idx
            prev_entity = matched_entity

        tagged_words.append((word_text, tag_id))

    rendered = _render_tagged_words_to_ui(tagged_words, rng)
    if rendered is None:
        return None
    img, words, bboxes, ner_tags = rendered
    return {
        "image": img,
        "words": words,
        "bboxes": bboxes,
        "ner_tags": ner_tags,
        "source": "hf_ai4privacy",
    }


def adapt_visual_hf_record(
    record: Mapping[str, Any],
    *,
    label_names: Sequence[str] | None = None,
    source_name: str = "hf_visual",
) -> dict[str, Any] | None:
    """Normalize a visual-document HF record (e.g., WebPII/FUNSD-style) into canonical format."""
    image = record.get("image")
    if not isinstance(image, Image.Image):
        return None
    rgb_img = image.convert("RGB")
    img_w, img_h = rgb_img.size

    raw_words = record.get("words") or record.get("tokens")
    raw_boxes = record.get("bboxes") or record.get("boxes")
    raw_tags = record.get("ner_tags") or record.get("labels")
    if not (raw_words and raw_boxes and raw_tags):
        return None
    if not (len(raw_words) == len(raw_boxes) == len(raw_tags)):
        return None

    out_words: list[str] = []
    out_boxes: list[list[int]] = []
    out_tags: list[int] = []
    prev_ent: str | None = None

    for word, box, raw_tag in zip(raw_words, raw_boxes, raw_tags, strict=True):
        word_str = str(word).strip()
        if not word_str:
            continue
        norm_box = _clamp_box_1000(box, img_w, img_h)
        if norm_box is None:
            continue

        if isinstance(raw_tag, int) and label_names is not None and 0 <= raw_tag < len(label_names):
            tag_str = label_names[raw_tag]
        else:
            tag_str = str(raw_tag)

        canonical = normalize_entity_label(tag_str)
        if canonical is None:
            tag_id = LABEL2ID["O"]
            prev_ent = None
        else:
            is_inside = tag_str.upper().startswith("I-") and prev_ent == canonical
            prefix = "I" if is_inside else "B"
            tag_id = LABEL2ID[f"{prefix}-{canonical}"]
            prev_ent = canonical

        out_words.append(word_str)
        out_boxes.append(norm_box)
        out_tags.append(tag_id)

    if not out_words:
        return None
    return {
        "image": rgb_img,
        "words": out_words,
        "bboxes": out_boxes,
        "ner_tags": out_tags,
        "source": source_name,
    }
