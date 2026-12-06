"""Offline LayoutLMv3 INT8 ONNX multimodal (pixels + 2D boxes + text) PII detector."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image

from pii_redactor.detectors.base import merge_word_geometry
from pii_redactor.models import Detection, DetectionType, TextLine, WordBox
from pii_redactor.ocr.line_builder import estimate_dominant_angle
from pii_redactor.prep import PreparedImage

_ENTITY_TO_DETECTION_TYPE: dict[str, DetectionType] = {
    "PERSON": DetectionType.PERSON,
    "ADDRESS": DetectionType.ADDRESS,
    "ORG": DetectionType.ORG,
    "SECRET": DetectionType.PASSWORD,
}


class ModelNotFoundError(FileNotFoundError):
    """Raised when the local ONNX model bundle directory or required files are missing."""


class ONNXSessionProtocol(Protocol):
    """Minimal protocol satisfied by onnxruntime.InferenceSession and test doubles."""

    def run(
        self,
        output_names: list[str] | None,
        input_feed: dict[str, NDArray[Any]],
    ) -> list[NDArray[Any]]:
        ...


@dataclass(frozen=True, slots=True)
class LayoutLMv3Config:
    """Preprocessing and label configuration loaded from label_map.json."""

    id2label: dict[int, str]
    max_length: int = 512
    image_size: int = 224
    image_mean: tuple[float, float, float] = (0.5, 0.5, 0.5)
    image_std: tuple[float, float, float] = (0.5, 0.5, 0.5)

    @classmethod
    def from_json_file(cls, path: Path) -> LayoutLMv3Config:
        raw = json.loads(path.read_text(encoding="utf-8"))
        id2label = {int(k): str(v) for k, v in raw["id2label"].items()}
        mean = tuple(float(x) for x in raw.get("image_mean", (0.5, 0.5, 0.5)))
        std = tuple(float(x) for x in raw.get("image_std", (0.5, 0.5, 0.5)))
        if len(mean) != 3 or len(std) != 3:
            raise ValueError("image_mean and image_std must have 3 channels")
        return cls(
            id2label=id2label,
            max_length=int(raw.get("max_length", 512)),
            image_size=int(raw.get("image_size", 224)),
            image_mean=(mean[0], mean[1], mean[2]),
            image_std=(std[0], std[1], std[2]),
        )


def _softmax(logits: NDArray[np.float32]) -> NDArray[np.float32]:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return np.asarray(exp / np.sum(exp, axis=-1, keepdims=True), dtype=np.float32)


def _rotate_image_and_boxes_to_upright(
    rgb_image: NDArray[np.uint8],
    words: Sequence[WordBox],
    angle_deg: float,
) -> tuple[NDArray[np.uint8], list[tuple[int, int, int, int]]]:
    """Rotate image and transform word boxes into [0..1000] upright coordinates."""
    orig_h, orig_w = rgb_image.shape[:2]
    if abs(angle_deg) <= 3.0:
        return rgb_image, [w.box.to_normalized_1000(orig_w, orig_h) for w in words]

    # Positive angle_deg in line_builder means baseline runs clockwise; rotate CCW by +angle_deg.
    rad = math.radians(angle_deg)
    cos_a = math.cos(rad)
    sin_a = math.sin(rad)

    cx, cy = orig_w / 2.0, orig_h / 2.0
    rot_mat = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
    new_w = max(1, round(abs(orig_w * cos_a) + abs(orig_h * sin_a)))
    new_h = max(1, round(abs(orig_h * cos_a) + abs(orig_w * sin_a)))
    rot_mat[0, 2] += (new_w / 2.0) - cx
    rot_mat[1, 2] += (new_h / 2.0) - cy

    upright_rgb = np.asarray(
        cv2.warpAffine(
            rgb_image,
            rot_mat,
            (new_w, new_h),
            flags=cv2.INTER_LINEAR,
            borderValue=(255, 255, 255),
        ),
        dtype=np.uint8,
    )

    norm_boxes: list[tuple[int, int, int, int]] = []
    for word in words:
        pts: Sequence[tuple[int, int]] = (
            word.polygon
            if word.polygon is not None
            else (
                (word.box.x, word.box.y),
                (word.box.x2, word.box.y),
                (word.box.x2, word.box.y2),
                (word.box.x, word.box.y2),
            )
        )
        txs = [rot_mat[0, 0] * px + rot_mat[0, 1] * py + rot_mat[0, 2] for px, py in pts]
        tys = [rot_mat[1, 0] * px + rot_mat[1, 1] * py + rot_mat[1, 2] for px, py in pts]
        x1 = max(0, min(999, round(min(txs) * 1000.0 / new_w)))
        y1 = max(0, min(999, round(min(tys) * 1000.0 / new_h)))
        x2 = max(x1 + 1, min(1000, round(max(txs) * 1000.0 / new_w)))
        y2 = max(y1 + 1, min(1000, round(max(tys) * 1000.0 / new_h)))
        norm_boxes.append((x1, y1, x2, y2))

    return upright_rgb, norm_boxes


def _encode_pixel_values(
    rgb_image: NDArray[np.uint8],
    config: LayoutLMv3Config,
) -> NDArray[np.float32]:
    """Resize RGB image to (image_size, image_size) and normalize to NCHW float32."""
    pil_img = Image.fromarray(rgb_image, mode="RGB").resize(
        (config.image_size, config.image_size),
        resample=Image.Resampling.BILINEAR,
    )
    arr = np.asarray(pil_img, dtype=np.float32) / 255.0
    mean = np.asarray(config.image_mean, dtype=np.float32).reshape(1, 1, 3)
    std = np.asarray(config.image_std, dtype=np.float32).reshape(1, 1, 3)
    norm = (arr - mean) / std
    chw = np.transpose(norm, (2, 0, 1))
    return np.expand_dims(chw, axis=0).astype(np.float32)


class LayoutLMv3Detector:
    """Offline LayoutLMv3 INT8 ONNX detector satisfying the NERBackend protocol."""

    def __init__(
        self,
        model_dir: Path | str = Path("models/pii_ner_onnx"),
        *,
        min_confidence: float = 0.5,
        session: ONNXSessionProtocol | None = None,
        tokenizer: Any | None = None,
        config: LayoutLMv3Config | None = None,
    ) -> None:
        if not 0.0 <= min_confidence <= 1.0:
            raise ValueError("min_confidence must be in [0.0, 1.0]")
        self._model_dir = Path(model_dir)
        self._min_confidence = min_confidence
        self._session: ONNXSessionProtocol | None = session
        self._tokenizer: Any | None = tokenizer
        self._config: LayoutLMv3Config | None = config

    @property
    def name(self) -> str:
        """Detector identifier."""
        return "layoutlmv3_onnx"

    def is_available(self) -> bool:
        """Return True when all required local ONNX bundle files (or mocks) exist."""
        if self._session is not None and self._tokenizer is not None and self._config is not None:
            return True
        return (
            (self._model_dir / "model.int8.onnx").is_file()
            and (self._model_dir / "tokenizer.json").is_file()
            and (self._model_dir / "label_map.json").is_file()
        )

    def _ensure_loaded(self) -> tuple[ONNXSessionProtocol, Any, LayoutLMv3Config]:
        if self._config is None:
            cfg_path = self._model_dir / "label_map.json"
            if not cfg_path.is_file():
                raise ModelNotFoundError(
                    f"Missing LayoutLMv3 label_map.json at '{cfg_path}'. "
                    "Run training/colab_finetune_layoutlmv3.py and extract pii_ner_onnx.zip."
                )
            self._config = LayoutLMv3Config.from_json_file(cfg_path)

        if self._tokenizer is None:
            tok_path = self._model_dir / "tokenizer.json"
            if not tok_path.is_file():
                raise ModelNotFoundError(f"Missing LayoutLMv3 tokenizer.json at '{tok_path}'.")
            from tokenizers import Tokenizer

            self._tokenizer = Tokenizer.from_file(str(tok_path))

        if self._session is None:
            onnx_path = self._model_dir / "model.int8.onnx"
            if not onnx_path.is_file():
                raise ModelNotFoundError(f"Missing LayoutLMv3 weights at '{onnx_path}'.")
            import onnxruntime as ort  # type: ignore[import-untyped]

            self._session = ort.InferenceSession(
                str(onnx_path), providers=["CPUExecutionProvider"]
            )

        return self._session, self._tokenizer, self._config

    def _special_token_id(self, tokenizer: Any, candidates: Sequence[str], default: int) -> int:
        for tok in candidates:
            tid = tokenizer.token_to_id(tok)
            if tid is not None:
                return int(tid)
        return default

    def _predict_word_labels(
        self,
        words: Sequence[WordBox],
        norm_boxes: Sequence[tuple[int, int, int, int]],
        pixel_values: NDArray[np.float32],
    ) -> list[tuple[str, float]]:
        session, tokenizer, config = self._ensure_loaded()
        cls_id = self._special_token_id(tokenizer, ("<s>", "[CLS]"), 0)
        sep_id = self._special_token_id(tokenizer, ("</s>", "[SEP]"), 2)

        encoding = tokenizer.encode(
            [w.text for w in words],
            is_pretokenized=True,
            add_special_tokens=False,
        )
        token_ids: list[int] = list(encoding.ids)
        word_ids: list[int | None] = list(encoding.word_ids)

        word_preds: list[tuple[str, float] | None] = [None] * len(words)
        chunk_capacity = max(8, config.max_length - 2)

        start = 0
        while start < len(token_ids):
            end = min(len(token_ids), start + chunk_capacity)
            # Avoid cutting inside a word across chunks when possible.
            if (
                end < len(token_ids)
                and word_ids[end] is not None
                and word_ids[end] == word_ids[end - 1]
            ):
                back = end - 1
                while back > start and word_ids[back] == word_ids[end]:
                    back -= 1
                if back > start:
                    end = back

            chunk_toks = token_ids[start:end]
            chunk_wids = word_ids[start:end]

            full_ids = [cls_id, *chunk_toks, sep_id]
            full_mask = [1] * len(full_ids)
            full_boxes: list[tuple[int, int, int, int]] = [(0, 0, 0, 0)]
            for wid in chunk_wids:
                if wid is None or wid < 0 or wid >= len(norm_boxes):
                    full_boxes.append((0, 0, 0, 0))
                else:
                    full_boxes.append(norm_boxes[wid])
            full_boxes.append((0, 0, 0, 0))

            logits = session.run(
                ["logits"],
                {
                    "input_ids": np.asarray([full_ids], dtype=np.int64),
                    "attention_mask": np.asarray([full_mask], dtype=np.int64),
                    "bbox": np.asarray([full_boxes], dtype=np.int64),
                    "pixel_values": pixel_values,
                },
            )[0]
            probs = _softmax(np.asarray(logits[0], dtype=np.float32))

            for sub_idx, wid in enumerate(chunk_wids, start=1):
                if wid is None or word_preds[wid] is not None:
                    continue
                row_probs = probs[sub_idx]
                pred_id = int(np.argmax(row_probs))
                conf = float(row_probs[pred_id])
                label = config.id2label.get(pred_id, "O")
                word_preds[wid] = (label, conf)

            start = end

        return [pred if pred is not None else ("O", 1.0) for pred in word_preds]

    def _decode_bio_spans(
        self,
        words: Sequence[WordBox],
        predictions: Sequence[tuple[str, float]],
    ) -> list[Detection]:
        detections: list[Detection] = []
        active_entity: str | None = None
        active_words: list[WordBox] = []
        active_confs: list[float] = []

        def flush() -> None:
            nonlocal active_entity, active_words, active_confs
            if active_entity is not None and active_words:
                avg_conf = sum(active_confs) / len(active_confs)
                if avg_conf >= self._min_confidence:
                    det_type = _ENTITY_TO_DETECTION_TYPE.get(active_entity)
                    if det_type is not None:
                        box, polygon = merge_word_geometry(active_words)
                        detections.append(
                            Detection(
                                category=det_type,
                                method=self.name,
                                box=box,
                                confidence=min(1.0, max(0.0, avg_conf)),
                                polygon=polygon,
                            )
                        )
            active_entity = None
            active_words = []
            active_confs = []

        for word, (label, conf) in zip(words, predictions, strict=True):
            if label == "O" or "-" not in label:
                flush()
                continue
            prefix, ent = label.split("-", 1)
            if prefix == "B":
                flush()
                active_entity = ent
                active_words = [word]
                active_confs = [conf]
            elif prefix == "I" and active_entity == ent:
                active_words.append(word)
                active_confs.append(conf)
            elif prefix == "I":
                flush()
                active_entity = ent
                active_words = [word]
                active_confs = [conf]
            else:
                flush()

        flush()
        return detections

    def detect(self, prepared: PreparedImage, lines: Sequence[TextLine]) -> list[Detection]:
        """Run offline LayoutLMv3 ONNX inference and return original-grid Detections."""
        words = [word for line in lines for word in line.words]
        if not words:
            return []

        _, _, config = self._ensure_loaded()
        angle_deg = estimate_dominant_angle(words)
        upright_rgb, norm_boxes = _rotate_image_and_boxes_to_upright(
            prepared.original_rgb, words, angle_deg
        )
        pixel_values = _encode_pixel_values(upright_rgb, config)
        predictions = self._predict_word_labels(words, norm_boxes, pixel_values)
        return self._decode_bio_spans(words, predictions)


def load_bundle_metrics(model_dir: Path | str = Path("models/pii_ner_onnx")) -> Mapping[str, Any]:
    """Read optional metrics.json shipped with the Colab bundle for reporting."""
    path = Path(model_dir) / "metrics.json"
    if not path.is_file():
        return {}
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data
