"""Offline tests for disjoint synthetic LayoutLMv3 corpus and HF dataset adapters."""

from __future__ import annotations

import json
import random
from pathlib import Path

from PIL import Image
from training.generate_layout_corpus import (
    ID2LABEL,
    SPLIT_POOLS,
    generate_corpus,
)
from training.hf_dataset_adapter import (
    adapt_visual_hf_record,
    normalize_entity_label,
    render_text_spans_to_layout_sample,
)


def _assert_valid_bio_sequence(tag_ids: list[int]) -> None:
    prev_type: str | None = None
    for tid in tag_ids:
        label = ID2LABEL[tid]
        if label == "O":
            prev_type = None
        elif label.startswith("B-"):
            prev_type = label[2:]
        elif label.startswith("I-"):
            ent = label[2:]
            assert prev_type == ent, f"Invalid BIO transition to {label} after {prev_type}"
        else:
            raise AssertionError(f"Unknown label {label}")


def test_split_entity_pools_are_strictly_disjoint_l_ft4() -> None:
    for field in ("first_names", "last_names", "streets", "cities_pins", "orgs", "secrets"):
        tr = set(getattr(SPLIT_POOLS["train"], field))
        va = set(getattr(SPLIT_POOLS["val"], field))
        ho = set(getattr(SPLIT_POOLS["test_holdout"], field))
        assert tr.isdisjoint(va), f"train/val overlap in {field}"
        assert tr.isdisjoint(ho), f"train/holdout overlap in {field}"
        assert va.isdisjoint(ho), f"val/holdout overlap in {field}"


def test_generate_corpus_produces_valid_images_boxes_and_bio_tags(tmp_path: Path) -> None:
    manifests = generate_corpus(tmp_path, train_count=6, val_count=3, holdout_count=3, seed=42)
    assert set(manifests.keys()) == {"train", "val", "test_holdout"}

    for split, manifest_path in manifests.items():
        rows = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines()]
        assert len(rows) == (6 if split == "train" else 3)
        for row in rows:
            img_path = tmp_path / row["image_path"]
            assert img_path.is_file()
            with Image.open(img_path) as im:
                assert im.mode == "RGB"
                assert im.size[0] >= 700

            words = row["words"]
            boxes = row["bboxes"]
            tags = row["ner_tags"]
            assert len(words) > 0
            assert len(words) == len(boxes) == len(tags)
            for x1, y1, x2, y2 in boxes:
                assert 0 <= x1 < x2 <= 1000
                assert 0 <= y1 < y2 <= 1000
            _assert_valid_bio_sequence(tags)


def test_hf_label_mapping_and_ai4privacy_renderer() -> None:
    assert normalize_entity_label("FIRSTNAME") == "PERSON"
    assert normalize_entity_label("B-STREET") == "ADDRESS"
    assert normalize_entity_label("COMPANYNAME") == "ORG"
    assert normalize_entity_label("PASSWORD") == "SECRET"
    assert normalize_entity_label("DATE") is None

    text = "Contact Meera Kapoor from Malabar Payments at MG Road Pune using pass99!"
    masks = [
        {"start": text.index("Meera Kapoor"), "end": text.index(" from"), "label": "FULLNAME"},
        {"start": text.index("Malabar Payments"), "end": text.index(" at"), "label": "COMPANYNAME"},
        {"start": text.index("MG Road Pune"), "end": text.index(" using"), "label": "STREET"},
        {"start": text.index("pass99!"), "end": len(text), "label": "PASSWORD"},
    ]
    sample = render_text_spans_to_layout_sample(text, masks, rng=random.Random(7))
    assert sample is not None
    assert isinstance(sample["image"], Image.Image)
    assert len(sample["words"]) == len(sample["bboxes"]) == len(sample["ner_tags"])
    _assert_valid_bio_sequence(sample["ner_tags"])

    labels = [ID2LABEL[t] for t in sample["ner_tags"]]
    assert "B-PERSON" in labels and "I-PERSON" in labels
    assert "B-ORG" in labels and "I-ORG" in labels
    assert "B-ADDRESS" in labels and "I-ADDRESS" in labels
    assert "B-SECRET" in labels


def test_adapt_visual_hf_record_normalizes_pixels_and_labels() -> None:
    img = Image.new("RGB", (2000, 1000), (255, 255, 255))
    record = {
        "image": img,
        "tokens": ["Name:", "Asha", "Rao", "Company:", "Acme"],
        "bboxes": [
            [100, 100, 220, 140],
            [240, 100, 340, 140],
            [350, 100, 440, 140],
            [100, 200, 260, 240],
            [280, 200, 400, 240],
        ],
        "ner_tags": ["O", "B-PER", "I-PER", "O", "B-ORG"],
    }
    adapted = adapt_visual_hf_record(record)
    assert adapted is not None
    assert adapted["words"] == ["Name:", "Asha", "Rao", "Company:", "Acme"]
    # x2=440 on width 2000 -> 220 in [0..1000] scale
    assert adapted["bboxes"][2][2] == 220
    assert [ID2LABEL[t] for t in adapted["ner_tags"]] == [
        "O",
        "B-PERSON",
        "I-PERSON",
        "O",
        "B-ORG",
    ]
