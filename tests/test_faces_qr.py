"""Tests for local MediaPipe BlazeFace, OpenCV Haar fallback, and multi-QR detector."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pytest
from numpy.typing import NDArray
from PIL import Image

from pii_redactor.detectors import (
    AdaptiveFaceDetector,
    BlazeFaceDetector,
    FaceBackend,
    FaceModelNotFoundError,
    HaarCascadeFaceDetector,
    detect_qr_codes,
)
from pii_redactor.models import BoundingBox, DetectionType
from pii_redactor.prep import load_and_prepare


@dataclass
class _FakeMPBox:
    origin_x: int
    origin_y: int
    width: int
    height: int


@dataclass
class _FakeMPCat:
    score: float


@dataclass
class _FakeMPDetection:
    bounding_box: _FakeMPBox
    categories: list[_FakeMPCat]


@dataclass
class _FakeMPResult:
    detections: list[_FakeMPDetection]


class _FakeBlazeFaceEngine:
    def __init__(self, target_center_marker: tuple[int, int, int] = (200, 60, 60)) -> None:
        self._marker = target_center_marker

    def detect(self, rgb_image: NDArray[np.uint8]) -> _FakeMPResult:
        # Locate colored avatar square inside upright image and report face detections.
        mask = (
            (rgb_image[:, :, 0] > 170)
            & (rgb_image[:, :, 1] < 90)
            & (rgb_image[:, :, 2] < 90)
        )
        ys, xs = np.where(mask)
        if xs.size == 0:
            return _FakeMPResult(detections=[])
        x1, x2 = int(xs.min()), int(xs.max())
        y1, y2 = int(ys.min()), int(ys.max())
        det = _FakeMPDetection(
            bounding_box=_FakeMPBox(
                origin_x=x1, origin_y=y1, width=x2 - x1 + 1, height=y2 - y1 + 1
            ),
            categories=[_FakeMPCat(score=0.93)],
        )
        # Include an overlapping lower-confidence duplicate to verify IoU dedup.
        dup = _FakeMPDetection(
            bounding_box=_FakeMPBox(
                origin_x=x1 + 1, origin_y=y1 + 1, width=x2 - x1, height=y2 - y1
            ),
            categories=[_FakeMPCat(score=0.61)],
        )
        return _FakeMPResult(detections=[det, dup])


def test_blazeface_missing_model_and_adaptive_haar_fallback_l_fq1(tmp_path: Path) -> None:
    missing_path = tmp_path / "blaze_face_short_range.tflite"
    bf = BlazeFaceDetector(missing_path)
    assert isinstance(bf, FaceBackend)
    assert bf.is_available() is False

    rgb = np.full((240, 320, 3), 240, dtype=np.uint8)
    prepared = load_and_prepare(rgb, upscale_min_width=0, upscale_min_dim=0)

    with pytest.raises(FaceModelNotFoundError, match="Missing local BlazeFace model"):
        bf.detect_faces(prepared)

    haar = HaarCascadeFaceDetector()
    assert isinstance(haar, FaceBackend)
    assert haar.is_available() is callable(getattr(cv2, "CascadeClassifier", None))
    assert haar.detect_faces(prepared) == []

    adaptive = AdaptiveFaceDetector(missing_path)
    assert adaptive.name == "opencv_haar_face"
    assert adaptive.is_available() is haar.is_available()
    assert adaptive.detect_faces(prepared) == []


def test_haar_degrades_gracefully_without_cascade_or_cv2_data(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    rgb = np.full((240, 320, 3), 240, dtype=np.uint8)
    prepared = load_and_prepare(rgb, upscale_min_width=0, upscale_min_dim=0)

    monkeypatch.delattr(cv2, "CascadeClassifier", raising=False)
    monkeypatch.delattr(cv2, "data", raising=False)
    monkeypatch.setattr(cv2, "__file__", None, raising=False)

    haar = HaarCascadeFaceDetector()
    assert haar.is_available() is False
    assert haar.detect_faces(prepared) == []

    adaptive = AdaptiveFaceDetector(tmp_path / "missing_blaze.tflite")
    assert adaptive.is_available() is False
    assert adaptive.detect_faces(prepared) == []

    with pytest.raises(FaceModelNotFoundError, match="Missing OpenCV Haar cascade"):
        HaarCascadeFaceDetector(cascade_path=tmp_path / "missing_cascade.xml")


def test_haar_detects_when_cascade_classifier_is_available(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cascade_xml = tmp_path / "haarcascade_frontalface_default.xml"
    cascade_xml.write_text("<opencv_storage/>", encoding="utf-8")

    class _FakeCascade:
        def __init__(self, path: str) -> None:
            self.path = path

        def empty(self) -> bool:
            return False

        def detectMultiScale(
            self,
            gray: NDArray[np.uint8],
            *,
            scaleFactor: float,
            minNeighbors: int,
            minSize: tuple[int, int],
        ) -> list[tuple[int, int, int, int]]:
            assert gray.ndim == 2
            assert scaleFactor > 1.0
            assert minNeighbors >= 1
            assert minSize == (24, 24)
            return [(40, 50, 80, 80)]

    monkeypatch.setattr(cv2, "CascadeClassifier", _FakeCascade, raising=False)

    haar = HaarCascadeFaceDetector(cascade_path=cascade_xml)
    assert haar.is_available() is True

    rgb = np.full((240, 320, 3), 240, dtype=np.uint8)
    prepared = load_and_prepare(rgb, upscale_min_width=0, upscale_min_dim=0)
    dets = haar.detect_faces(prepared)
    assert len(dets) == 1
    assert dets[0].category == DetectionType.FACE
    assert dets[0].method == "opencv_haar_face"
    assert dets[0].box == BoundingBox(x=40, y=50, width=80, height=80)

    adaptive = AdaptiveFaceDetector(tmp_path / "missing_blaze.tflite")
    assert adaptive.is_available() is True
    assert len(adaptive.detect_faces(prepared)) == 1


def test_blazeface_uprights_rotated_photo_and_maps_back_l_fq2() -> None:
    # Draw a distinct red square avatar at (x=120..200, y=100..180), then rotate image by -45 deg.
    canvas = Image.new("RGB", (400, 400), (245, 245, 245))
    arr = np.asarray(canvas).copy()
    arr[100:180, 120:200] = (210, 40, 40)
    rotated = Image.fromarray(arr).rotate(-45, expand=False, fillcolor=(245, 245, 245))
    rot_arr = np.asarray(rotated, dtype=np.uint8)

    # Locate ground-truth red pixels in rotated image.
    gt_mask = (rot_arr[:, :, 0] > 170) & (rot_arr[:, :, 1] < 90)
    gt_ys, gt_xs = np.where(gt_mask)
    gt_box = BoundingBox(
        x=int(gt_xs.min()),
        y=int(gt_ys.min()),
        width=int(gt_xs.max() - gt_xs.min() + 1),
        height=int(gt_ys.max() - gt_ys.min() + 1),
    )

    prepared = load_and_prepare(rot_arr, upscale_min_width=0, upscale_min_dim=0)
    bf = BlazeFaceDetector(detector=_FakeBlazeFaceEngine())
    # PIL rotate(-45) rotated CW; upright restoration passes +45 deg CCW -> wait: check angle!
    # In line_builder convention, a +45 deg CW baseline requires angle_deg=+45.0 to bring upright.
    dets = bf.detect_faces(prepared, angle_deg=45.0)

    assert len(dets) == 1
    det = dets[0]
    assert det.category == DetectionType.FACE
    assert det.confidence == pytest.approx(0.93)
    assert det.polygon is not None and len(det.polygon) == 4
    # Predicted box must tightly overlap ground-truth rotated red square!
    ix1 = max(det.box.x, gt_box.x)
    iy1 = max(det.box.y, gt_box.y)
    ix2 = min(det.box.x2, gt_box.x2)
    iy2 = min(det.box.y2, gt_box.y2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    assert inter / gt_box.area >= 0.85


def _make_qr_patch(payload: str, scale: int = 5, border: int = 16) -> NDArray[np.uint8]:
    enc = cv2.QRCodeEncoder.create()
    raw = np.asarray(enc.encode(payload), dtype=np.uint8)
    big = cv2.resize(
        raw, (raw.shape[1] * scale, raw.shape[0] * scale), interpolation=cv2.INTER_NEAREST
    )
    bordered = cv2.copyMakeBorder(
        big, border, border, border, border, cv2.BORDER_CONSTANT, value=255
    )
    return np.asarray(cv2.cvtColor(bordered, cv2.COLOR_GRAY2RGB), dtype=np.uint8)


def test_detect_qr_codes_multiple_and_dark_mode_l_fq3() -> None:
    canvas = np.full((420, 700, 3), 245, dtype=np.uint8)
    qr1 = _make_qr_patch("upi://pay?pa=demo@bank")
    qr2 = _make_qr_patch("otpauth://totp/Demo?secret=JBSWY3DPEHPK3PXP")
    h1, w1 = qr1.shape[:2]
    h2, w2 = qr2.shape[:2]
    canvas[40 : 40 + h1, 50 : 50 + w1] = qr1
    canvas[60 : 60 + h2, 380 : 380 + w2] = qr2

    prep_light = load_and_prepare(canvas, upscale_min_width=0, upscale_min_dim=0)
    dets = detect_qr_codes(prep_light)
    assert len(dets) == 2
    assert all(d.category == DetectionType.QR_CODE for d in dets)
    assert all(d.polygon is not None and len(d.polygon) == 4 for d in dets)

    # Also test dark-mode inverted white-on-black QR code.
    dark_canvas = np.full((320, 360, 3), 18, dtype=np.uint8)
    inv_qr = cv2.bitwise_not(qr1)
    dark_canvas[40 : 40 + h1, 60 : 60 + w1] = inv_qr
    prep_dark = load_and_prepare(dark_canvas, upscale_min_width=0, upscale_min_dim=0)
    assert prep_dark.is_dark_mode is True
    dark_dets = detect_qr_codes(prep_dark)
    assert len(dark_dets) == 1
    assert dark_dets[0].box.x >= 50 and dark_dets[0].box.x2 <= 60 + w1


def test_detect_qr_codes_tilted_qr_l_fq3() -> None:
    qr = _make_qr_patch("upi://pay?pa=tilted@bank", scale=6, border=24)
    canvas = Image.new("RGB", (460, 460), (245, 245, 245))
    qr_pil = Image.fromarray(qr)
    canvas.paste(qr_pil, (110, 110))
    rotated = np.asarray(canvas.rotate(25, expand=False, fillcolor=(245, 245, 245)), dtype=np.uint8)

    prep = load_and_prepare(rotated, upscale_min_width=0, upscale_min_dim=0)
    dets = detect_qr_codes(prep)
    assert len(dets) == 1
    assert dets[0].category == DetectionType.QR_CODE
    assert dets[0].polygon is not None and len(dets[0].polygon) == 4
