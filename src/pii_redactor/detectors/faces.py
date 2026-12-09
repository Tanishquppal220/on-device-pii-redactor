"""Local face detection via MediaPipe BlazeFace (Tasks API) with OpenCV Haar fallback."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import cv2
import numpy as np
from numpy.typing import NDArray

from pii_redactor.models import BoundingBox, Detection, DetectionType, Polygon
from pii_redactor.ocr.base import box_iou
from pii_redactor.prep import PreparedImage


class FaceModelNotFoundError(FileNotFoundError):
    """Raised when the local BlazeFace .tflite model file is missing."""


@runtime_checkable
class FaceBackend(Protocol):
    """Interface for local on-device face detectors."""

    @property
    def name(self) -> str:
        """Human-readable identifier of the face detector."""
        ...

    def detect_faces(self, prepared: PreparedImage, *, angle_deg: float = 0.0) -> list[Detection]:
        """Detect faces and return Detections in original image coordinates."""
        ...


def _rotate_upright_with_inverse(
    rgb_image: NDArray[np.uint8],
    angle_deg: float,
) -> tuple[NDArray[np.uint8], NDArray[np.float64] | None]:
    """Rotate image upright when |angle_deg| > 3 deg and return inverse 2x3 affine matrix."""
    if abs(angle_deg) <= 3.0:
        return rgb_image, None

    orig_h, orig_w = rgb_image.shape[:2]
    rad = math.radians(angle_deg)
    cos_a = math.cos(rad)
    sin_a = math.sin(rad)

    cx, cy = orig_w / 2.0, orig_h / 2.0
    rot_mat = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
    new_w = max(1, round(abs(orig_w * cos_a) + abs(orig_h * sin_a)))
    new_h = max(1, round(abs(orig_h * cos_a) + abs(orig_w * sin_a)))
    rot_mat[0, 2] += (new_w / 2.0) - cx
    rot_mat[1, 2] += (new_h / 2.0) - cy

    upright = np.asarray(
        cv2.warpAffine(
            rgb_image,
            rot_mat,
            (new_w, new_h),
            flags=cv2.INTER_LINEAR,
            borderValue=(255, 255, 255),
        ),
        dtype=np.uint8,
    )
    inv_mat = np.asarray(cv2.invertAffineTransform(rot_mat), dtype=np.float64)
    return upright, inv_mat


def _map_upright_rect_to_original(
    x: float,
    y: float,
    w: float,
    h: float,
    inv_mat: NDArray[np.float64] | None,
    orig_w: int,
    orig_h: int,
) -> tuple[BoundingBox, Polygon] | None:
    """Map an upright detection rectangle back to clamped original image box and polygon."""
    if w <= 0.0 or h <= 0.0 or orig_w <= 0 or orig_h <= 0:
        return None

    corners = ((x, y), (x + w, y), (x + w, y + h), (x, y + h))
    mapped_pts: list[tuple[int, int]] = []
    for px, py in corners:
        if inv_mat is not None:
            ox = float(inv_mat[0, 0] * px + inv_mat[0, 1] * py + inv_mat[0, 2])
            oy = float(inv_mat[1, 0] * px + inv_mat[1, 1] * py + inv_mat[1, 2])
        else:
            ox, oy = px, py
        mapped_pts.append((max(0, min(orig_w, round(ox))), max(0, min(orig_h, round(oy)))))

    poly = tuple(mapped_pts)
    box = BoundingBox.from_polygon(poly, orig_w, orig_h)
    if box is None:
        return None
    return box, poly


def _deduplicate_detections(
    detections: Sequence[Detection], iou_thresh: float = 0.45
) -> list[Detection]:
    ordered = sorted(detections, key=lambda d: d.confidence, reverse=True)
    kept: list[Detection] = []
    for cand in ordered:
        if any(box_iou(cand.box, ex.box) >= iou_thresh for ex in kept):
            continue
        kept.append(cand)
    return kept


class BlazeFaceDetector:
    """Local MediaPipe Tasks FaceDetector (BlazeFace) backend."""

    def __init__(
        self,
        model_path: Path | str = Path("models/blaze_face_short_range.tflite"),
        *,
        min_confidence: float = 0.5,
        detector: Any | None = None,
    ) -> None:
        if not 0.0 <= min_confidence <= 1.0:
            raise ValueError("min_confidence must be in [0.0, 1.0]")
        self._model_path = Path(model_path)
        self._min_confidence = min_confidence
        self._detector: Any | None = detector

    @property
    def name(self) -> str:
        """Backend identifier."""
        return "blazeface"

    def is_available(self) -> bool:
        """Return True iff local .tflite asset exists (or injected detector is provided)."""
        return self._detector is not None or self._model_path.is_file()

    def _get_detector(self) -> Any:
        if self._detector is not None:
            return self._detector
        if not self._model_path.is_file():
            raise FaceModelNotFoundError(
                f"Missing local BlazeFace model at '{self._model_path}'. "
                "Place blaze_face_short_range.tflite there for MediaPipe face detection."
            )
        from mediapipe.tasks.python import vision  # type: ignore[import-untyped]
        from mediapipe.tasks.python.core import base_options  # type: ignore[import-untyped]

        options = vision.FaceDetectorOptions(
            base_options=base_options.BaseOptions(model_asset_path=str(self._model_path)),
            min_detection_confidence=self._min_confidence,
        )
        self._detector = vision.FaceDetector.create_from_options(options)
        return self._detector

    def detect_faces(self, prepared: PreparedImage, *, angle_deg: float = 0.0) -> list[Detection]:
        """Run MediaPipe BlazeFace locally and map boxes back to original pixels."""
        detector = self._get_detector()
        upright_rgb, inv_mat = _rotate_upright_with_inverse(prepared.original_rgb, angle_deg)

        try:
            import mediapipe as mp  # type: ignore[import-untyped]

            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=upright_rgb)
            result = detector.detect(mp_img)
        except TypeError:
            # Test doubles that expect a raw numpy array directly.
            result = detector.detect(upright_rgb)

        detections: list[Detection] = []
        for raw_det in getattr(result, "detections", ()) or ():
            bbox = raw_det.bounding_box
            cats = getattr(raw_det, "categories", ()) or ()
            score = float(cats[0].score) if cats else self._min_confidence
            if score < self._min_confidence:
                continue
            mapped = _map_upright_rect_to_original(
                float(bbox.origin_x),
                float(bbox.origin_y),
                float(bbox.width),
                float(bbox.height),
                inv_mat,
                prepared.orig_width,
                prepared.orig_height,
            )
            if mapped is None:
                continue
            box, poly = mapped
            detections.append(
                Detection(
                    category=DetectionType.FACE,
                    method=self.name,
                    box=box,
                    confidence=min(1.0, max(0.0, score)),
                    polygon=poly,
                )
            )
        return _deduplicate_detections(detections)


def _resolve_haar_cascade_path(cascade_path: Path | str | None) -> Path | None:
    """Resolve OpenCV Haar cascade XML path safely across OpenCV 4 and 5."""
    if cascade_path is not None:
        return Path(cascade_path)

    data_mod = getattr(cv2, "data", None)
    haarcascades = getattr(data_mod, "haarcascades", None)
    if isinstance(haarcascades, str) and haarcascades:
        candidate = Path(haarcascades) / "haarcascade_frontalface_default.xml"
        if candidate.is_file():
            return candidate

    cv2_file = getattr(cv2, "__file__", None)
    if isinstance(cv2_file, str) and cv2_file:
        candidate = Path(cv2_file).resolve().parent / "data" / "haarcascade_frontalface_default.xml"
        if candidate.is_file():
            return candidate

    return None


class HaarCascadeFaceDetector:
    """Zero-download offline OpenCV Haar Cascade face detector fallback."""

    def __init__(
        self,
        *,
        cascade_path: Path | str | None = None,
        scale_factor: float = 1.1,
        min_neighbors: int = 5,
        min_size: tuple[int, int] = (24, 24),
    ) -> None:
        self._explicit_cascade_path = Path(cascade_path) if cascade_path is not None else None
        self._scale_factor = scale_factor
        self._min_neighbors = min_neighbors
        self._min_size = min_size
        self._cascade: Any | None = None

        if self._explicit_cascade_path is not None and not self._explicit_cascade_path.is_file():
            raise FaceModelNotFoundError(
                f"Missing OpenCV Haar cascade at '{self._explicit_cascade_path}'."
            )

        cascade_cls = getattr(cv2, "CascadeClassifier", None)
        resolved = _resolve_haar_cascade_path(self._explicit_cascade_path)
        if callable(cascade_cls) and resolved is not None and resolved.is_file():
            cascade = cascade_cls(str(resolved))
            empty_fn = getattr(cascade, "empty", None)
            if not (callable(empty_fn) and empty_fn()):
                self._cascade = cascade

    @property
    def name(self) -> str:
        """Backend identifier."""
        return "opencv_haar_face"

    def is_available(self) -> bool:
        """Return True iff OpenCV CascadeClassifier and a local cascade XML are available."""
        if self._cascade is None:
            return False
        if not callable(getattr(cv2, "CascadeClassifier", None)):
            return False
        resolved = _resolve_haar_cascade_path(self._explicit_cascade_path)
        return resolved is not None and resolved.is_file()

    def detect_faces(self, prepared: PreparedImage, *, angle_deg: float = 0.0) -> list[Detection]:
        """Run Haar cascade on upright/deskewed grayscale image and map boxes back."""
        if not self.is_available() or self._cascade is None:
            return []
        upright_rgb, inv_mat = _rotate_upright_with_inverse(prepared.original_rgb, angle_deg)
        gray = cv2.cvtColor(upright_rgb, cv2.COLOR_RGB2GRAY)
        rects = self._cascade.detectMultiScale(
            gray,
            scaleFactor=self._scale_factor,
            minNeighbors=self._min_neighbors,
            minSize=self._min_size,
        )
        detections: list[Detection] = []
        for rect in rects:
            x, y, w, h = (float(rect[0]), float(rect[1]), float(rect[2]), float(rect[3]))
            mapped = _map_upright_rect_to_original(
                x, y, w, h, inv_mat, prepared.orig_width, prepared.orig_height
            )
            if mapped is None:
                continue
            box, poly = mapped
            detections.append(
                Detection(
                    category=DetectionType.FACE,
                    method=self.name,
                    box=box,
                    confidence=0.80,
                    polygon=poly,
                )
            )
        return _deduplicate_detections(detections)


class AdaptiveFaceDetector:
    """Uses BlazeFace when local .tflite exists, otherwise OpenCV Haar fallback."""

    def __init__(
        self,
        blazeface_model_path: Path | str = Path("models/blaze_face_short_range.tflite"),
        *,
        min_confidence: float = 0.5,
    ) -> None:
        self._blazeface = BlazeFaceDetector(blazeface_model_path, min_confidence=min_confidence)
        self._fallback: HaarCascadeFaceDetector | None = None

    @property
    def name(self) -> str:
        """Active face backend identifier."""
        return self._blazeface.name if self._blazeface.is_available() else "opencv_haar_face"

    def _get_fallback(self) -> HaarCascadeFaceDetector:
        if self._fallback is None:
            self._fallback = HaarCascadeFaceDetector()
        return self._fallback

    def is_available(self) -> bool:
        """Return True iff BlazeFace or the OpenCV Haar fallback is available."""
        return self._blazeface.is_available() or self._get_fallback().is_available()

    def detect_faces(self, prepared: PreparedImage, *, angle_deg: float = 0.0) -> list[Detection]:
        """Detect faces using BlazeFace if available locally, else Haar cascade."""
        if self._blazeface.is_available():
            return self._blazeface.detect_faces(prepared, angle_deg=angle_deg)
        fallback = self._get_fallback()
        if not fallback.is_available():
            return []
        return fallback.detect_faces(prepared, angle_deg=angle_deg)
