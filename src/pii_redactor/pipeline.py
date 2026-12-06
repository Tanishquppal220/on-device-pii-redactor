"""End-to-end 4-layer redaction pipeline with cross-layer dedup and remediation."""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from pii_redactor.detectors import (
    AdaptiveFaceDetector,
    FaceBackend,
    LayoutLMv3Detector,
    ModelNotFoundError,
    NERBackend,
    PresidioBaselineDetector,
    detect_label_neighbors,
    detect_qr_codes,
    detect_rule_pii,
)
from pii_redactor.masking import apply_redactions
from pii_redactor.models import Detection, DetectionType, RedactionAuditLog, StageTimingMs
from pii_redactor.ocr import OCRBackend, RapidOCRBackend, build_lines, estimate_dominant_angle
from pii_redactor.ocr.base import box_containment, box_iou
from pii_redactor.prep import PreparedImage, load_and_prepare
from pii_redactor.verifier import VerificationResult, verify_zero_leak

_METHOD_PRIORITY: dict[str, int] = {
    "api_key_prefix": 100,
    "verhoeff": 95,
    "luhn": 90,
    "pan_regex": 85,
    "email_regex": 80,
    "phone_regex": 75,
    "high_entropy": 70,
    "label_neighbor_inline": 65,
    "label_neighbor": 60,
    "layoutlmv3_onnx": 50,
    "presidio_spacy": 45,
    "opencv_qr": 40,
    "blazeface": 35,
    "opencv_haar_face": 30,
}

_VISUAL_CATEGORIES: frozenset[DetectionType] = frozenset(
    {DetectionType.FACE, DetectionType.QR_CODE}
)


class PipelineMode(StrEnum):
    """Execution mode controlling local multimodal/NER layer selection."""

    AUTO = "auto"
    FAST = "fast"
    FULL = "full"


@dataclass(frozen=True, slots=True)
class PipelineResult:
    """Output of running RedactionPipeline on a single screenshot or document image."""

    sanitized_rgb: NDArray[np.uint8]
    audit: RedactionAuditLog


def _deduplicate_detections(
    detections: Sequence[Detection],
    *,
    iou_threshold: float = 0.5,
    containment_threshold: float = 0.85,
) -> list[Detection]:
    """Suppress duplicate detections within the same modality (text vs visual)."""
    ordered = sorted(
        detections,
        key=lambda d: (_METHOD_PRIORITY.get(d.method, 10), d.confidence),
        reverse=True,
    )
    kept: list[Detection] = []
    for cand in ordered:
        cand_is_visual = cand.category in _VISUAL_CATEGORIES
        overlaps = False
        for existing in kept:
            ex_is_visual = existing.category in _VISUAL_CATEGORIES
            # Keep visual detections (faces/QRs) independent from text boxes.
            if cand_is_visual != ex_is_visual:
                continue
            if cand_is_visual and cand.category != existing.category:
                continue
            if (
                box_iou(cand.box, existing.box) >= iou_threshold
                or box_containment(cand.box, existing.box) >= containment_threshold
            ):
                overlaps = True
                break
        if not overlaps:
            kept.append(cand)
    return kept


def save_rgb_image(rgb_array: NDArray[np.uint8], out_path: Path | str) -> Path:
    """Persist an RGB uint8 image cleanly (lossless PNG default, Q95 for JPEG)."""
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    pil_img = Image.fromarray(rgb_array, mode="RGB")
    suffix = dest.suffix.lower()
    if suffix in (".jpg", ".jpeg"):
        pil_img.save(dest, format="JPEG", quality=95)
    else:
        pil_img.save(dest, format="PNG")
    return dest


class RedactionPipeline:
    """End-to-end 4-layer local privacy redaction & zero-leak verification orchestrator."""

    def __init__(
        self,
        *,
        ocr_backend: OCRBackend | None = None,
        ner_backend: NERBackend | None = None,
        face_backend: FaceBackend | None = None,
        mode: PipelineMode | str = PipelineMode.AUTO,
        model_dir: Path | str = Path("models/pii_ner_onnx"),
        blazeface_model_path: Path | str = Path("models/blaze_face_short_range.tflite"),
        remediation_padding_px: int = 10,
    ) -> None:
        self._mode = PipelineMode(mode)
        self._ocr_backend: OCRBackend = (
            ocr_backend if ocr_backend is not None else RapidOCRBackend()
        )
        self._face_backend: FaceBackend = (
            face_backend
            if face_backend is not None
            else AdaptiveFaceDetector(blazeface_model_path)
        )
        self._ner_backend: NERBackend | None = self._resolve_ner_backend(
            ner_backend=ner_backend,
            mode=self._mode,
            model_dir=Path(model_dir),
        )
        self._remediation_padding_px = remediation_padding_px

    @staticmethod
    def _resolve_ner_backend(
        *,
        ner_backend: NERBackend | None,
        mode: PipelineMode,
        model_dir: Path,
    ) -> NERBackend | None:
        if mode == PipelineMode.FAST:
            return None
        if ner_backend is not None:
            return ner_backend
        mm = LayoutLMv3Detector(model_dir=model_dir)
        if mode == PipelineMode.FULL:
            if not mm.is_available():
                raise ModelNotFoundError(
                    f"Full mode requires a local LayoutLMv3 ONNX bundle at '{model_dir}'."
                )
            return mm
        if mm.is_available():
            return mm
        presidio = PresidioBaselineDetector()
        if presidio.is_available():
            return presidio
        return None

    def _run_verify(self, sanitized_rgb: NDArray[np.uint8]) -> VerificationResult:
        return verify_zero_leak(
            sanitized_rgb,
            self._ocr_backend,
            face_backend=self._face_backend,
            ner_backend=self._ner_backend,
            check_qr=True,
        )

    def redact(self, source: str | Path | bytes | NDArray[np.uint8]) -> PipelineResult:
        """Run prep, OCR, detectors, masking, and zero-leak verification on an image."""
        t0 = time.perf_counter()

        t_prep_start = time.perf_counter()
        prepared: PreparedImage = load_and_prepare(source)
        prep_ms = (time.perf_counter() - t_prep_start) * 1000.0

        t_ocr_start = time.perf_counter()
        words = self._ocr_backend.extract_words(prepared)
        lines = build_lines(words)
        angle_deg = estimate_dominant_angle(words)
        ocr_ms = (time.perf_counter() - t_ocr_start) * 1000.0

        t_rules_start = time.perf_counter()
        rule_dets = detect_rule_pii(lines)
        neighbor_dets = detect_label_neighbors(lines)
        rules_ms = (time.perf_counter() - t_rules_start) * 1000.0

        t_mm_start = time.perf_counter()
        ner_dets = (
            self._ner_backend.detect(prepared, lines) if self._ner_backend is not None else []
        )
        mm_ms = (time.perf_counter() - t_mm_start) * 1000.0

        t_fq_start = time.perf_counter()
        qr_dets = detect_qr_codes(prepared)
        face_dets = self._face_backend.detect_faces(prepared, angle_deg=angle_deg)
        fq_ms = (time.perf_counter() - t_fq_start) * 1000.0

        t_mask_start = time.perf_counter()
        merged = _deduplicate_detections(
            [*rule_dets, *neighbor_dets, *ner_dets, *qr_dets, *face_dets]
        )
        sanitized = apply_redactions(prepared, merged)
        mask_ms = (time.perf_counter() - t_mask_start) * 1000.0

        t_verify_start = time.perf_counter()
        verification = self._run_verify(sanitized)
        if not verification.passed and verification.residual_detections:
            # One expanded-padding remediation pass for clipped character edges (L-PL1).
            remediated_prep = load_and_prepare(
                sanitized, upscale_min_width=0, upscale_min_dim=0
            )
            sanitized = apply_redactions(
                remediated_prep,
                verification.residual_detections,
                text_padding_px=self._remediation_padding_px,
            )
            merged = _deduplicate_detections([*merged, *verification.residual_detections])
            verification = self._run_verify(sanitized)
        verify_ms = (time.perf_counter() - t_verify_start) * 1000.0

        total_ms = (time.perf_counter() - t0) * 1000.0
        counts = dict(Counter(det.category for det in merged))

        audit = RedactionAuditLog(
            image_width=prepared.orig_width,
            image_height=prepared.orig_height,
            counts=counts,
            detections=tuple(merged),
            timings_ms=StageTimingMs(
                prep=round(prep_ms, 2),
                ocr=round(ocr_ms, 2),
                rules=round(rules_ms, 2),
                multimodal=round(mm_ms, 2),
                faces_qr=round(fq_ms, 2),
                masking=round(mask_ms, 2),
                verification=round(verify_ms, 2),
                total=round(total_ms, 2),
            ),
            zero_leak_passed=verification.passed,
            residual_leaks_count=verification.residual_count,
        )
        return PipelineResult(sanitized_rgb=sanitized, audit=audit)


def redact_image(
    source: str | Path | bytes | NDArray[np.uint8],
    *,
    out_path: Path | str | None = None,
    audit_path: Path | str | None = None,
    mode: PipelineMode | str = PipelineMode.AUTO,
    ocr_backend: OCRBackend | None = None,
    ner_backend: NERBackend | None = None,
    face_backend: FaceBackend | None = None,
    model_dir: Path | str = Path("models/pii_ner_onnx"),
) -> PipelineResult:
    """Convenience wrapper executing RedactionPipeline and optionally saving image/audit."""
    pipeline = RedactionPipeline(
        ocr_backend=ocr_backend,
        ner_backend=ner_backend,
        face_backend=face_backend,
        mode=mode,
        model_dir=model_dir,
    )
    result = pipeline.redact(source)
    if out_path is not None:
        save_rgb_image(result.sanitized_rgb, out_path)
    if audit_path is not None:
        dest = Path(audit_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(result.audit.model_dump_json(indent=2), encoding="utf-8")
    return result
