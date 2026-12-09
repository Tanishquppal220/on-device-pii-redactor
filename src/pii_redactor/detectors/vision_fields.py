"""Offline YOLO26 end-to-end NMS-free ONNX detector for ID cards and visual PII fields."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np
from numpy.typing import NDArray

from pii_redactor.models import BoundingBox, Detection, DetectionType
from pii_redactor.prep import PreparedImage

DEFAULT_INPUT_SIZE = 640
DEFAULT_CONF_THRESHOLD = 0.30
LETTERBOX_PAD_VALUE = (114, 114, 114)

_LABEL_TO_DETECTION_TYPE: dict[str, DetectionType] = {
    # Names / person identifiers
    "person": DetectionType.PERSON,
    "person_name": DetectionType.PERSON,
    "name": DetectionType.PERSON,
    "full_name": DetectionType.PERSON,
    "first_name": DetectionType.PERSON,
    "last_name": DetectionType.PERSON,
    "surname": DetectionType.PERSON,
    "given_name": DetectionType.PERSON,
    "father_name": DetectionType.PERSON,
    "fathers_name": DetectionType.PERSON,
    "holder_name": DetectionType.PERSON,
    "card_holder": DetectionType.PERSON,
    # Government ID numbers / Aadhaar / PAN
    "id_number": DetectionType.AADHAAR,
    "id_no": DetectionType.AADHAAR,
    "id": DetectionType.AADHAAR,
    "aadhaar": DetectionType.AADHAAR,
    "aadhar": DetectionType.AADHAAR,
    "aadhaar_number": DetectionType.AADHAAR,
    "aadhaar_no": DetectionType.AADHAAR,
    "aadhar_number": DetectionType.AADHAAR,
    "aadhar_no": DetectionType.AADHAAR,
    "uid": DetectionType.AADHAAR,
    "doc_number": DetectionType.AADHAAR,
    "document_number": DetectionType.AADHAAR,
    "pan": DetectionType.PAN,
    "pan_number": DetectionType.PAN,
    "pan_no": DetectionType.PAN,
    # Driving license
    "dl_no": DetectionType.DRIVING_LICENSE,
    "dl_number": DetectionType.DRIVING_LICENSE,
    "driving_license": DetectionType.DRIVING_LICENSE,
    "driving_license_number": DetectionType.DRIVING_LICENSE,
    "license_no": DetectionType.DRIVING_LICENSE,
    "license_number": DetectionType.DRIVING_LICENSE,
    # Passport / MRZ
    "passport": DetectionType.PASSPORT,
    "passport_mrz": DetectionType.PASSPORT,
    "mrz": DetectionType.PASSPORT,
    "passport_no": DetectionType.PASSPORT,
    "passport_number": DetectionType.PASSPORT,
    "machine_readable_zone": DetectionType.PASSPORT,
    # Date of birth
    "dob": DetectionType.DOB,
    "date_of_birth": DetectionType.DOB,
    "birth_date": DetectionType.DOB,
    "birthdate": DetectionType.DOB,
    "yob": DetectionType.DOB,
    # Address / organization
    "address": DetectionType.ADDRESS,
    "addr": DetectionType.ADDRESS,
    "permanent_address": DetectionType.ADDRESS,
    "residential_address": DetectionType.ADDRESS,
    "org": DetectionType.ORG,
    "organization": DetectionType.ORG,
    # Visual biometric / signature / QR fields
    "photo": DetectionType.FACE,
    "face": DetectionType.FACE,
    "portrait": DetectionType.FACE,
    "headshot": DetectionType.FACE,
    "avatar": DetectionType.FACE,
    "signature": DetectionType.SIGNATURE,
    "sign": DetectionType.SIGNATURE,
    "sig": DetectionType.SIGNATURE,
    "qr": DetectionType.QR_CODE,
    "qr_code": DetectionType.QR_CODE,
    "qrcode": DetectionType.QR_CODE,
}


class VisionModelNotFoundError(FileNotFoundError):
    """Raised when the local YOLO26 ONNX bundle or labels configuration is missing."""


class ONNXSessionProtocol(Protocol):
    """Minimal protocol satisfied by onnxruntime.InferenceSession and test doubles."""

    def run(
        self,
        output_names: list[str] | None,
        input_feed: dict[str, NDArray[Any]],
    ) -> list[NDArray[Any]]: ...


@dataclass(frozen=True, slots=True)
class YOLO26Config:
    """Preprocessing, confidence, and label mapping loaded from labels.json."""

    id2label: dict[int, str]
    input_size: int = DEFAULT_INPUT_SIZE
    conf_threshold: float = DEFAULT_CONF_THRESHOLD

    @classmethod
    def from_json_file(cls, path: Path) -> YOLO26Config:
        """Parse and validate a YOLO26 labels.json bundle metadata file."""
        raw = json.loads(path.read_text(encoding="utf-8"))
        if "id2label" not in raw or not isinstance(raw["id2label"], dict):
            raise ValueError(f"Missing or invalid 'id2label' mapping in '{path}'")
        id2label = {int(k): str(v) for k, v in raw["id2label"].items()}
        input_size = int(raw.get("input_size", DEFAULT_INPUT_SIZE))
        conf_threshold = float(raw.get("conf_threshold", DEFAULT_CONF_THRESHOLD))
        if input_size <= 0:
            raise ValueError(f"input_size must be positive, got {input_size}")
        if not 0.0 <= conf_threshold <= 1.0:
            raise ValueError(f"conf_threshold must be in [0.0, 1.0], got {conf_threshold}")
        return cls(
            id2label=id2label,
            input_size=input_size,
            conf_threshold=conf_threshold,
        )


@dataclass(frozen=True, slots=True)
class LetterboxResult:
    """Letterboxed NCHW float32 tensor plus exact coordinate-recovery metadata."""

    tensor: NDArray[np.float32]
    scale_x: float
    scale_y: float
    pad_left: int
    pad_top: int
    orig_width: int
    orig_height: int


def map_label_to_detection_type(raw_label: str) -> DetectionType | None:
    """Normalize a raw YOLO class label to a canonical DetectionType (or None if unmapped)."""
    norm = raw_label.strip().lower().replace("-", "_").replace(" ", "_")
    while "__" in norm:
        norm = norm.replace("__", "_")
    norm = norm.strip("_")
    if not norm:
        return None
    return _LABEL_TO_DETECTION_TYPE.get(norm)


def letterbox_image(
    rgb_image: NDArray[np.uint8],
    input_size: int = DEFAULT_INPUT_SIZE,
) -> LetterboxResult:
    """Resize RGB uint8 image with aspect preservation and Ultralytics (114, 114, 114) padding."""
    if input_size <= 0:
        raise ValueError(f"input_size must be positive, got {input_size}")
    if rgb_image.ndim != 3 or rgb_image.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) RGB image, got shape {rgb_image.shape}")

    orig_height, orig_width = int(rgb_image.shape[0]), int(rgb_image.shape[1])
    if orig_width <= 0 or orig_height <= 0:
        raise ValueError("Image dimensions must be positive")

    ratio = min(input_size / orig_width, input_size / orig_height)
    new_w = max(1, min(input_size, round(orig_width * ratio)))
    new_h = max(1, min(input_size, round(orig_height * ratio)))

    dw = (input_size - new_w) / 2.0
    dh = (input_size - new_h) / 2.0
    left = max(0, round(dw - 0.1))
    top = max(0, round(dh - 0.1))
    right = max(0, input_size - new_w - left)
    bottom = max(0, input_size - new_h - top)

    if (new_w, new_h) != (orig_width, orig_height):
        interp = cv2.INTER_AREA if ratio < 1.0 else cv2.INTER_LINEAR
        resized = np.asarray(
            cv2.resize(rgb_image, (new_w, new_h), interpolation=interp),
            dtype=np.uint8,
        )
    else:
        resized = rgb_image

    padded = np.asarray(
        cv2.copyMakeBorder(
            resized,
            top,
            bottom,
            left,
            right,
            cv2.BORDER_CONSTANT,
            value=LETTERBOX_PAD_VALUE,
        ),
        dtype=np.uint8,
    )

    normalized = np.ascontiguousarray(padded, dtype=np.float32) / np.float32(255.0)
    chw = np.transpose(normalized, (2, 0, 1))
    nchw = np.ascontiguousarray(np.expand_dims(chw, axis=0), dtype=np.float32)

    return LetterboxResult(
        tensor=nchw,
        scale_x=new_w / orig_width,
        scale_y=new_h / orig_height,
        pad_left=left,
        pad_top=top,
        orig_width=orig_width,
        orig_height=orig_height,
    )


def unletterbox_box(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    scale_x: float,
    scale_y: float,
    pad_left: int,
    pad_top: int,
    orig_width: int,
    orig_height: int,
) -> BoundingBox | None:
    """Project letterboxed xyxy coordinates back to clamped original image pixel coordinates."""
    if not (math.isfinite(x1) and math.isfinite(y1) and math.isfinite(x2) and math.isfinite(y2)):
        return None
    if scale_x <= 0.0 or scale_y <= 0.0 or orig_width <= 0 or orig_height <= 0:
        return None
    if x2 <= x1 or y2 <= y1:
        return None

    ox1 = max(0, min(orig_width, round((x1 - pad_left) / scale_x)))
    oy1 = max(0, min(orig_height, round((y1 - pad_top) / scale_y)))
    ox2 = max(0, min(orig_width, round((x2 - pad_left) / scale_x)))
    oy2 = max(0, min(orig_height, round((y2 - pad_top) / scale_y)))

    width = ox2 - ox1
    height = oy2 - oy1
    if width <= 0 or height <= 0:
        return None
    return BoundingBox(x=ox1, y=oy1, width=width, height=height)


class YOLO26IDDetector:
    """Local CPU-only YOLO26 end-to-end NMS-free ONNX detector for ID & visual PII fields."""

    def __init__(
        self,
        model_dir: Path | str = Path("models/id_field_yolo26"),
        *,
        conf_threshold: float | None = None,
        session: ONNXSessionProtocol | None = None,
        config: YOLO26Config | None = None,
    ) -> None:
        if conf_threshold is not None and not 0.0 <= conf_threshold <= 1.0:
            raise ValueError("conf_threshold must be in [0.0, 1.0]")
        self._model_dir = Path(model_dir)
        self._conf_override = conf_threshold
        self._session: ONNXSessionProtocol | None = session
        self._config: YOLO26Config | None = config

    @property
    def name(self) -> str:
        """Detector identifier."""
        return "yolo26_id_onnx"

    def _resolve_onnx_path(self) -> Path | None:
        for filename in ("model.onnx", "model.int8.onnx"):
            candidate = self._model_dir / filename
            if candidate.is_file():
                return candidate
        return None

    def is_available(self) -> bool:
        """Return True when labels.json and model.onnx (or model.int8.onnx) are available."""
        if self._session is not None and self._config is not None:
            return True
        return (self._model_dir / "labels.json").is_file() and self._resolve_onnx_path() is not None

    def _ensure_loaded(self) -> tuple[ONNXSessionProtocol, YOLO26Config]:
        if self._config is None:
            labels_path = self._model_dir / "labels.json"
            if not labels_path.is_file():
                raise VisionModelNotFoundError(
                    f"Missing YOLO26 labels.json at '{labels_path}'. "
                    "Run training/colab_finetune_yolo26_id.ipynb and extract id_field_yolo26.zip."
                )
            self._config = YOLO26Config.from_json_file(labels_path)

        if self._session is None:
            onnx_path = self._resolve_onnx_path()
            if onnx_path is None:
                raise VisionModelNotFoundError(
                    f"Missing YOLO26 ONNX weights (model.onnx or model.int8.onnx) in "
                    f"'{self._model_dir}'."
                )
            import onnxruntime as ort  # type: ignore[import-untyped]

            self._session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

        return self._session, self._config

    def _resolve_input_name(self, session: ONNXSessionProtocol) -> str:
        get_inputs = getattr(session, "get_inputs", None)
        if callable(get_inputs):
            inputs = get_inputs()
            if inputs:
                first_name = getattr(inputs[0], "name", None)
                if isinstance(first_name, str) and first_name:
                    return first_name
        return "images"

    def detect(self, prepared: PreparedImage) -> list[Detection]:
        """Run end-to-end NMS-free YOLO26 ONNX inference and return original-grid Detections."""
        if prepared.orig_width <= 0 or prepared.orig_height <= 0:
            return []

        session, config = self._ensure_loaded()
        threshold = (
            self._conf_override if self._conf_override is not None else config.conf_threshold
        )

        lb = letterbox_image(prepared.original_rgb, input_size=config.input_size)
        input_name = self._resolve_input_name(session)
        outputs = session.run(None, {input_name: lb.tensor})
        if not outputs:
            return []

        raw_preds = np.asarray(outputs[0], dtype=np.float32)
        if raw_preds.ndim == 3:
            if raw_preds.shape[0] == 0:
                return []
            rows = raw_preds[0]
        elif raw_preds.ndim == 2:
            rows = raw_preds
        else:
            raise ValueError(
                f"Expected YOLO26 ONNX output shape (1, N, 6) or (N, 6), got {raw_preds.shape}"
            )

        if rows.shape[-1] < 6:
            raise ValueError(f"Expected 6 columns [x1, y1, x2, y2, conf, cls_id], got {rows.shape}")

        detections: list[Detection] = []
        for row in rows:
            x1, y1, x2, y2, conf, cls_val = (float(row[i]) for i in range(6))
            if not math.isfinite(conf) or not math.isfinite(cls_val):
                continue
            if conf < threshold:
                continue

            cls_id = int(round(cls_val))
            raw_label = config.id2label.get(cls_id)
            if raw_label is None:
                continue
            category = map_label_to_detection_type(raw_label)
            if category is None:
                continue

            box = unletterbox_box(
                x1,
                y1,
                x2,
                y2,
                scale_x=lb.scale_x,
                scale_y=lb.scale_y,
                pad_left=lb.pad_left,
                pad_top=lb.pad_top,
                orig_width=lb.orig_width,
                orig_height=lb.orig_height,
            )
            if box is None:
                continue

            detections.append(
                Detection(
                    category=category,
                    method=self.name,
                    box=box,
                    confidence=min(1.0, max(0.0, conf)),
                )
            )

        return detections
