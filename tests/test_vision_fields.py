"""Offline tests for YOLO26 ONNX ID-field detector, letterbox math, and DetectionType."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from pii_redactor.detectors.vision_fields import (
    VisionModelNotFoundError,
    YOLO26Config,
    YOLO26IDDetector,
    letterbox_image,
    map_label_to_detection_type,
    unletterbox_box,
)
from pii_redactor.models import BoundingBox, DetectionType, RedactionAuditLog
from pii_redactor.prep import load_and_prepare

_UNIFIED_ID2LABEL: dict[str, str] = {
    "0": "PERSON_NAME",
    "1": "ID_NUMBER",
    "2": "DOB",
    "3": "ADDRESS",
    "4": "PHOTO",
    "5": "SIGNATURE",
    "6": "PASSPORT_MRZ",
}


@dataclass(frozen=True)
class _FakeInputMeta:
    name: str


class _FakeYOLO26Session:
    """Fake InferenceSession emitting [1, 300, 6] end-to-end NMS-free YOLO26 detections."""

    def __init__(
        self,
        detections_rows: list[list[float]],
        *,
        input_name: str = "images",
    ) -> None:
        self._rows = detections_rows
        self._input_name = input_name
        self.observed_inputs: list[dict[str, tuple[tuple[int, ...], str]]] = []
        self.observed_tensors: list[NDArray[np.float32]] = []

    def get_inputs(self) -> list[_FakeInputMeta]:
        return [_FakeInputMeta(name=self._input_name)]

    def run(
        self,
        output_names: list[str] | None,
        input_feed: dict[str, NDArray[Any]],
    ) -> list[NDArray[Any]]:
        del output_names
        assert self._input_name in input_feed
        tensor = input_feed[self._input_name]
        self.observed_inputs.append(
            {k: (tuple(v.shape), str(v.dtype)) for k, v in input_feed.items()}
        )
        self.observed_tensors.append(tensor)

        out = np.zeros((1, 300, 6), dtype=np.float32)
        for idx, row in enumerate(self._rows[:300]):
            out[0, idx, :] = np.asarray(row, dtype=np.float32)
        return [out]


def _write_labels_json(
    bundle_dir: Path,
    *,
    id2label: dict[str, str] | None = None,
    input_size: int = 640,
    conf_threshold: float = 0.30,
) -> Path:
    bundle_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "id2label": id2label if id2label is not None else _UNIFIED_ID2LABEL,
        "input_size": input_size,
        "conf_threshold": conf_threshold,
    }
    path = bundle_dir / "labels.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_detection_type_extends_cleanly_and_serializes() -> None:
    assert DetectionType.DOB == "DOB"
    assert DetectionType.SIGNATURE == "SIGNATURE"
    assert DetectionType.DRIVING_LICENSE == "DRIVING_LICENSE"
    assert DetectionType.PASSPORT == "PASSPORT"
    # Existing categories remain intact.
    assert DetectionType.AADHAAR == "AADHAAR"
    assert DetectionType.FACE == "FACE"

    audit = RedactionAuditLog(
        image_width=800,
        image_height=600,
        counts={
            DetectionType.DOB: 1,
            DetectionType.SIGNATURE: 1,
            DetectionType.DRIVING_LICENSE: 1,
            DetectionType.PASSPORT: 1,
        },
        zero_leak_passed=True,
    )
    assert audit.counts[DetectionType.PASSPORT] == 1


def test_missing_bundle_and_partial_bundle_raise_vision_model_not_found(tmp_path: Path) -> None:
    missing_dir = tmp_path / "missing_yolo26"
    detector = YOLO26IDDetector(missing_dir)
    assert detector.name == "yolo26_id_onnx"
    assert detector.is_available() is False

    rgb = np.full((320, 480, 3), 240, dtype=np.uint8)
    prepared = load_and_prepare(rgb, upscale_min_width=0, upscale_min_dim=0)

    with pytest.raises(VisionModelNotFoundError, match="labels.json") as exc_info:
        detector.detect(prepared)
    assert isinstance(exc_info.value, FileNotFoundError)

    # labels.json exists, but model.onnx / model.int8.onnx is missing.
    partial_dir = tmp_path / "partial_yolo26"
    _write_labels_json(partial_dir)
    partial_detector = YOLO26IDDetector(partial_dir)
    assert partial_detector.is_available() is False
    with pytest.raises(VisionModelNotFoundError, match=r"model\.onnx"):
        partial_detector.detect(prepared)

    # model.int8.onnx fallback is recognized by is_available().
    (partial_dir / "model.int8.onnx").write_bytes(b"stub")
    assert partial_detector.is_available() is True


@pytest.mark.parametrize(
    ("orig_w", "orig_h", "orig_box"),
    [
        (1280, 720, (160, 90, 640, 360)),  # 16:9 landscape
        (720, 1280, (120, 300, 540, 820)),  # 9:16 portrait
        (1001, 503, (50, 40, 450, 260)),  # odd dimensions
    ],
)
def test_letterbox_and_unletterbox_nonsquare_roundtrip(
    orig_w: int,
    orig_h: int,
    orig_box: tuple[int, int, int, int],
) -> None:
    rgb = np.full((orig_h, orig_w, 3), 200, dtype=np.uint8)
    lb = letterbox_image(rgb, input_size=640)

    assert lb.tensor.shape == (1, 3, 640, 640)
    assert lb.tensor.dtype == np.float32
    assert float(lb.tensor.min()) >= 0.0
    assert float(lb.tensor.max()) <= 1.0

    # Verify (114, 114, 114) gray border padding in unused margins.
    expected_pad = np.float32(114.0 / 255.0)
    if orig_w > orig_h:
        assert lb.pad_left == 0
        assert lb.pad_top > 0
        assert math.isclose(float(lb.tensor[0, 0, 0, 0]), float(expected_pad), abs_tol=1e-5)
    else:
        assert lb.pad_top == 0
        assert lb.pad_left > 0
        assert math.isclose(float(lb.tensor[0, 0, 0, 0]), float(expected_pad), abs_tol=1e-5)

    # Forward-project original box to 640x640 letterbox coords, then un-letterbox back.
    ox1, oy1, ox2, oy2 = orig_box
    lx1 = ox1 * lb.scale_x + lb.pad_left
    ly1 = oy1 * lb.scale_y + lb.pad_top
    lx2 = ox2 * lb.scale_x + lb.pad_left
    ly2 = oy2 * lb.scale_y + lb.pad_top

    recovered = unletterbox_box(
        lx1,
        ly1,
        lx2,
        ly2,
        scale_x=lb.scale_x,
        scale_y=lb.scale_y,
        pad_left=lb.pad_left,
        pad_top=lb.pad_top,
        orig_width=orig_w,
        orig_height=orig_h,
    )
    assert recovered == BoundingBox(x=ox1, y=oy1, width=ox2 - ox1, height=oy2 - oy1)

    # Boxes slightly overflowing into letterbox padding are clamped cleanly to image bounds.
    clamped = unletterbox_box(
        -15.0,
        -20.0,
        655.0,
        660.0,
        scale_x=lb.scale_x,
        scale_y=lb.scale_y,
        pad_left=lb.pad_left,
        pad_top=lb.pad_top,
        orig_width=orig_w,
        orig_height=orig_h,
    )
    assert clamped == BoundingBox(x=0, y=0, width=orig_w, height=orig_h)

    # Box wholly inside top padding returns None.
    if lb.pad_top > 10:
        assert (
            unletterbox_box(
                10.0,
                1.0,
                100.0,
                float(lb.pad_top - 2),
                scale_x=lb.scale_x,
                scale_y=lb.scale_y,
                pad_left=lb.pad_left,
                pad_top=lb.pad_top,
                orig_width=orig_w,
                orig_height=orig_h,
            )
            is None
        )


def test_yolo26_decodes_300x6_tensor_filters_threshold_and_maps_coords(tmp_path: Path) -> None:
    labels_path = _write_labels_json(tmp_path / "bundle", conf_threshold=0.30)
    config = YOLO26Config.from_json_file(labels_path)

    # Non-square 1280x640 image -> ratio=0.5, new=(640, 320), pad_left=0, pad_top=160.
    rgb = np.full((640, 1280, 3), 240, dtype=np.uint8)
    prepared = load_and_prepare(rgb, upscale_min_width=0, upscale_min_dim=0)

    # Construct [1, 300, 6] detections in 640x640 letterbox space:
    # 1) PERSON_NAME (cls 0) at orig (100, 80, 400, 140) -> lb (50, 200, 200, 230), conf=0.91
    # 2) SIGNATURE (cls 5) at orig (800, 440, 1100, 560) -> lb (400, 380, 550, 440), conf=0.45
    # 3) PASSPORT_MRZ (cls 6) below threshold conf=0.29 -> filtered out
    # 4) Unknown cls 99 -> filtered out
    # 5) Degenerate box inside top pad [10, 10, 80, 40] -> filtered out
    # 6) NaN confidence -> filtered out
    rows: list[list[float]] = [
        [50.0, 200.0, 200.0, 230.0, 0.91, 0.0],
        [400.0, 380.0, 550.0, 440.0, 0.45, 5.0],
        [60.0, 300.0, 500.0, 360.0, 0.29, 6.0],
        [60.0, 300.0, 500.0, 360.0, 0.88, 99.0],
        [10.0, 10.0, 80.0, 40.0, 0.95, 1.0],
        [50.0, 200.0, 100.0, 220.0, float("nan"), 2.0],
    ]
    fake_session = _FakeYOLO26Session(rows, input_name="images")
    detector = YOLO26IDDetector(tmp_path / "bundle", session=fake_session, config=config)
    assert detector.is_available() is True

    detections = detector.detect(prepared)
    assert fake_session.observed_inputs == [{"images": ((1, 3, 640, 640), "float32")}]
    assert len(detections) == 2

    assert detections[0].category == DetectionType.PERSON
    assert detections[0].method == "yolo26_id_onnx"
    assert detections[0].box == BoundingBox(x=100, y=80, width=300, height=60)
    assert math.isclose(detections[0].confidence, 0.91, abs_tol=1e-5)

    assert detections[1].category == DetectionType.SIGNATURE
    assert detections[1].box == BoundingBox(x=800, y=440, width=300, height=120)
    assert math.isclose(detections[1].confidence, 0.45, abs_tol=1e-5)

    # Higher constructor conf_threshold overrides labels.json threshold.
    strict_detector = YOLO26IDDetector(
        tmp_path / "bundle",
        conf_threshold=0.60,
        session=fake_session,
        config=config,
    )
    strict_detections = strict_detector.detect(prepared)
    assert len(strict_detections) == 1
    assert strict_detections[0].category == DetectionType.PERSON


def test_label_normalization_covers_canonical_and_unified_classes() -> None:
    expected = {
        "PERSON_NAME": DetectionType.PERSON,
        "person": DetectionType.PERSON,
        "name": DetectionType.PERSON,
        "ID_NUMBER": DetectionType.AADHAAR,
        "id_number": DetectionType.AADHAAR,
        "aadhaar": DetectionType.AADHAAR,
        "pan": DetectionType.PAN,
        "dl_no": DetectionType.DRIVING_LICENSE,
        "driving-license": DetectionType.DRIVING_LICENSE,
        "passport": DetectionType.PASSPORT,
        "PASSPORT_MRZ": DetectionType.PASSPORT,
        "mrz": DetectionType.PASSPORT,
        "DOB": DetectionType.DOB,
        "date of birth": DetectionType.DOB,
        "ADDRESS": DetectionType.ADDRESS,
        "PHOTO": DetectionType.FACE,
        "face": DetectionType.FACE,
        "SIGNATURE": DetectionType.SIGNATURE,
        "signature": DetectionType.SIGNATURE,
    }
    for raw_label, target_cat in expected.items():
        assert map_label_to_detection_type(raw_label) == target_cat

    # Whole-card / unknown labels must return None rather than crashing.
    assert map_label_to_detection_type("id_card") is None
    assert map_label_to_detection_type("   ") is None
