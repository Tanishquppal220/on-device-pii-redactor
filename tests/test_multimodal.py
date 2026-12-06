"""Offline tests for LayoutLMv3 ONNX detector, Presidio baseline, and L-MM1..L-MM4."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray
from tokenizers import Tokenizer, models, pre_tokenizers

from pii_redactor.detectors import (
    BaselineEntitySpan,
    LayoutLMv3Config,
    LayoutLMv3Detector,
    ModelNotFoundError,
    NERBackend,
    NERModelUnavailableError,
    PresidioBaselineDetector,
    load_bundle_metrics,
)
from pii_redactor.models import BoundingBox, DetectionType, WordBox
from pii_redactor.ocr import build_lines
from pii_redactor.prep import load_and_prepare

_TEST_ID2LABEL: dict[str, str] = {
    "0": "O",
    "1": "B-PERSON",
    "2": "I-PERSON",
    "3": "B-ADDRESS",
    "4": "I-ADDRESS",
    "5": "B-ORG",
    "6": "I-ORG",
    "7": "B-SECRET",
    "8": "I-SECRET",
}


def _build_test_bundle_files(
    bundle_dir: Path, vocab: dict[str, int], max_length: int = 512
) -> None:
    bundle_dir.mkdir(parents=True, exist_ok=True)
    full_vocab = {"<s>": 0, "<pad>": 1, "</s>": 2, "[UNK]": 3, **vocab}
    tok = Tokenizer(models.WordLevel(vocab=full_vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.save(str(bundle_dir / "tokenizer.json"))

    label_cfg = {
        "base_model": "microsoft/layoutlmv3-base",
        "onnx_opset": 17,
        "id2label": _TEST_ID2LABEL,
        "max_length": max_length,
        "image_size": 224,
        "image_mean": [0.5, 0.5, 0.5],
        "image_std": [0.5, 0.5, 0.5],
    }
    (bundle_dir / "label_map.json").write_text(json.dumps(label_cfg), encoding="utf-8")


class _ScriptedONNXSession:
    """Fake InferenceSession scoring token IDs directly to verify full pipeline wiring."""

    def __init__(self, token_to_label_id: dict[int, int], num_labels: int = 9) -> None:
        self._map = token_to_label_id
        self._num_labels = num_labels
        self.calls: list[dict[str, tuple[int, ...]]] = []
        self.observed_boxes: list[list[list[int]]] = []

    def run(
        self,
        output_names: list[str] | None,
        input_feed: dict[str, NDArray[Any]],
    ) -> list[NDArray[Any]]:
        del output_names
        input_ids = input_feed["input_ids"]
        pixel_values = input_feed["pixel_values"]
        bbox = input_feed["bbox"]
        assert pixel_values.shape == (1, 3, 224, 224)
        assert pixel_values.dtype == np.float32
        self.calls.append({k: tuple(v.shape) for k, v in input_feed.items()})
        self.observed_boxes.append(bbox[0].tolist())

        seq_len = input_ids.shape[1]
        logits = np.full((1, seq_len, self._num_labels), -5.0, dtype=np.float32)
        for idx, tid in enumerate(input_ids[0]):
            lbl_id = self._map.get(int(tid), 0)
            logits[0, idx, lbl_id] = 5.0
        return [logits]


def _wb(text: str, x: int, y: int, w: int = 70, h: int = 20) -> WordBox:
    return WordBox(
        text=text,
        box=BoundingBox(x=x, y=y, width=w, height=h),
        confidence=0.98,
        polygon=((x, y), (x + w, y), (x + w, y + h), (x, y + h)),
    )


def test_missing_bundle_raises_model_not_found_l_mm1(tmp_path: Path) -> None:
    detector = LayoutLMv3Detector(tmp_path / "nonexistent")
    assert isinstance(detector, NERBackend)
    assert detector.is_available() is False
    assert load_bundle_metrics(tmp_path / "nonexistent") == {}

    rgb = np.full((200, 300, 3), 245, dtype=np.uint8)
    prepared = load_and_prepare(rgb, upscale_min_width=0, upscale_min_dim=0)
    lines = build_lines([_wb("Aarav", 20, 20)])

    with pytest.raises(ModelNotFoundError, match="label_map.json"):
        detector.detect(prepared, lines)


def test_layoutlmv3_detector_decodes_bio_spans_and_chunks_overflow_l_mm3(tmp_path: Path) -> None:
    vocab = {
        "Owner:": 10,
        "Tanvi": 11,
        "Sengupta": 12,
        "at": 13,
        "Powai": 14,
        "Mumbai": 15,
        "Secret:": 16,
        "xK9mP2": 17,
    }
    bundle_dir = tmp_path / "pii_ner_onnx"
    # max_length=6 -> chunk capacity = 4 tokens; forces 8 words across 2 chunks!
    _build_test_bundle_files(bundle_dir, vocab, max_length=6)
    tok = Tokenizer.from_file(str(bundle_dir / "tokenizer.json"))
    cfg = LayoutLMv3Config.from_json_file(bundle_dir / "label_map.json")

    session = _ScriptedONNXSession(
        {
            11: 1,  # B-PERSON
            12: 2,  # I-PERSON
            14: 3,  # B-ADDRESS
            15: 4,  # I-ADDRESS
            17: 7,  # B-SECRET -> DetectionType.PASSWORD
        }
    )
    detector = LayoutLMv3Detector(bundle_dir, session=session, tokenizer=tok, config=cfg)

    words = [
        _wb("Owner:", 20, 30),
        _wb("Tanvi", 100, 30),
        _wb("Sengupta", 180, 30),
        _wb("at", 260, 30, w=25),
        _wb("Powai", 20, 70),
        _wb("Mumbai", 100, 70),
        _wb("Secret:", 20, 110),
        _wb("xK9mP2", 100, 110),
    ]
    lines = build_lines(words)
    rgb = np.full((240, 400, 3), 245, dtype=np.uint8)
    prepared = load_and_prepare(rgb, upscale_min_width=0, upscale_min_dim=0)

    dets = detector.detect(prepared, lines)
    assert len(session.calls) == 2  # Chunked cleanly across 2 ONNX invocations.
    assert [d.category for d in dets] == [
        DetectionType.PERSON,
        DetectionType.ADDRESS,
        DetectionType.PASSWORD,
    ]
    assert dets[0].box == BoundingBox(x=100, y=30, width=150, height=20)
    assert dets[2].box == BoundingBox(x=100, y=110, width=70, height=20)


def test_layoutlmv3_detector_uprights_rotated_photo_and_keeps_original_boxes_l_mm2(
    tmp_path: Path,
) -> None:
    vocab = {"Ishaan": 11, "Malhotra": 12}
    bundle_dir = tmp_path / "pii_ner_onnx"
    _build_test_bundle_files(bundle_dir, vocab)
    tok = Tokenizer.from_file(str(bundle_dir / "tokenizer.json"))
    cfg = LayoutLMv3Config.from_json_file(bundle_dir / "label_map.json")
    session = _ScriptedONNXSession({11: 1, 12: 2})
    detector = LayoutLMv3Detector(bundle_dir, session=session, tokenizer=tok, config=cfg)

    rad = math.radians(-45.0)
    ux, uy = math.cos(rad), math.sin(rad)
    vx, vy = -uy, ux

    tilted_words: list[WordBox] = []
    for idx, text in enumerate(("Ishaan", "Malhotra")):
        cx = 200.0 + idx * 80.0 * ux
        cy = 300.0 + idx * 80.0 * uy
        hw, hh = 32.0, 10.0
        corners = (
            (round(cx - hw * ux - hh * vx), round(cy - hw * uy - hh * vy)),
            (round(cx + hw * ux - hh * vx), round(cy + hw * uy - hh * vy)),
            (round(cx + hw * ux + hh * vx), round(cy + hw * uy + hh * vy)),
            (round(cx - hw * ux + hh * vx), round(cy - hw * uy + hh * vy)),
        )
        xs = [p[0] for p in corners]
        ys = [p[1] for p in corners]
        tilted_words.append(
            WordBox(
                text=text,
                box=BoundingBox(
                    x=min(xs), y=min(ys), width=max(xs) - min(xs), height=max(ys) - min(ys)
                ),
                confidence=0.98,
                polygon=corners,
            )
        )

    lines = build_lines(tilted_words)
    rgb = np.full((500, 500, 3), 245, dtype=np.uint8)
    prepared = load_and_prepare(rgb, upscale_min_width=0, upscale_min_dim=0)

    dets = detector.detect(prepared, lines)
    assert len(dets) == 1
    assert dets[0].category == DetectionType.PERSON
    # Original tilted polygon is preserved on returned Detection.
    assert dets[0].polygon is not None

    # In the upright transformed boxes sent to ONNX, both words share nearly the same y1!
    sent_boxes = session.observed_boxes[0]  # [CLS, Ishaan, Malhotra, SEP]
    assert abs(sent_boxes[1][1] - sent_boxes[2][1]) <= 15
    assert sent_boxes[1][0] < sent_boxes[2][0]


def test_presidio_baseline_offline_guard_and_span_mapping_l_mm4() -> None:
    missing_baseline = PresidioBaselineDetector(spacy_model="nonexistent_offline_model")
    assert isinstance(missing_baseline, NERBackend)
    assert missing_baseline.is_available() is False

    rgb = np.full((120, 400, 3), 245, dtype=np.uint8)
    prepared = load_and_prepare(rgb, upscale_min_width=0, upscale_min_dim=0)
    lines = build_lines(
        [_wb("Name:", 20, 20), _wb("Nandini", 100, 20), _wb("Hegde", 180, 20)]
    )

    with pytest.raises(NERModelUnavailableError, match="not installed"):
        missing_baseline.detect(prepared, lines)

    def fake_analyze(text: str) -> list[BaselineEntitySpan]:
        start = text.index("Nandini Hegde")
        return [
            BaselineEntitySpan(
                entity_type="PERSON",
                start=start,
                end=start + len("Nandini Hegde"),
                score=0.85,
            )
        ]

    baseline = PresidioBaselineDetector(analyze_fn=fake_analyze)
    dets = baseline.detect(prepared, lines)
    assert len(dets) == 1
    assert dets[0].category == DetectionType.PERSON
    assert dets[0].method == "presidio_spacy"
    assert dets[0].box == BoundingBox(x=100, y=20, width=150, height=20)
