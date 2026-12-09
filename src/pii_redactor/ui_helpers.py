"""Pure, UI-framework-free helpers for the local Streamlit redaction showcase (T-012)."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFont, ImageOps, UnidentifiedImageError

from pii_redactor.benchmark import generate_benchmark_sample
from pii_redactor.models import Detection, DetectionType, RedactionAuditLog

# Distinct RGB colors per detector family for optional presentation overlays (L-UI3).
_METHOD_RGB: dict[str, tuple[int, int, int]] = {
    "verhoeff": (34, 197, 94),
    "luhn": (16, 185, 129),
    "pan_regex": (20, 184, 166),
    "email_regex": (6, 182, 212),
    "phone_regex": (14, 165, 233),
    "api_key_prefix": (239, 68, 68),
    "high_entropy": (249, 115, 22),
    "label_neighbor": (245, 158, 11),
    "label_neighbor_inline": (245, 158, 11),
    "yolo26_id_onnx": (234, 88, 12),
    "layoutlmv3_onnx": (59, 130, 246),
    "presidio_spacy": (99, 102, 241),
    "opencv_qr": (168, 85, 247),
    "blazeface": (236, 72, 153),
    "opencv_haar_face": (236, 72, 153),
}
_DEFAULT_COLOR: tuple[int, int, int] = (234, 179, 8)

REDACTION_STYLE_OPTIONS: dict[str, str] = {
    "placeholder": "Placeholder Badge (<TAG>)",
    "black": "Solid Black Box",
}

VERIFY_MODE_OPTIONS: dict[bool, str] = {
    False: "Fast Verify (Merged Cropped Regions)",
    True: "Strict Verify (Full Image OCR + NER Re-scan)",
}

GOV_ID_PRESET_NOTICE: str = (
    "Updated Privacy Pipeline: fine-tuned YOLO26n ONNX (9.45 MB, ~77 ms CPU) + deterministic "
    "Aadhaar/PAN/Card checksums + label-preserving .env slicing + Multi-QR + fast cropped "
    "Zero-Leak verification (all demo presets use synthetic fake data — zero real PII)."
)

# Benchmark indices aligned with template = ("kyc_card", "dev_creds", "bank_portal", "mobile_upi")
_PRESET_SAMPLES: tuple[tuple[str, str, int, bool], ...] = (
    ("kyc_card", "Government KYC Card (Light Mode - Aadhaar, PAN, Name, Address)", 0, False),
    ("mobile_upi", "Rotated Wallet + UPI QR Card (Dark + Skew)", 7, True),
    ("bank_portal", "Card Settlement Statement (Dark Mode - Card, PAN, Address)", 3, False),
)


def decode_image_bytes(raw_bytes: bytes) -> NDArray[np.uint8]:
    """Decode uploaded image bytes purely in memory with EXIF orientation applied (L-UI2)."""
    if not raw_bytes:
        raise ValueError("Uploaded file is empty.")
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            transposed = ImageOps.exif_transpose(img)
            if transposed.mode in ("RGBA", "LA", "P"):
                rgba = transposed.convert("RGBA")
                bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                rgb = Image.alpha_composite(bg, rgba).convert("RGB")
            else:
                rgb = transposed.convert("RGB")
            return np.asarray(rgb, dtype=np.uint8)
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"Unable to decode uploaded image: {exc}") from exc


def encode_png_bytes(rgb_array: NDArray[np.uint8]) -> bytes:
    """Serialize an RGB uint8 numpy array as in-memory lossless PNG bytes (L-UI2)."""
    buf = io.BytesIO()
    Image.fromarray(rgb_array, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def _color_for_method(method: str) -> tuple[int, int, int]:
    return _METHOD_RGB.get(method, _DEFAULT_COLOR)


def _draw_single_annotation(canvas: NDArray[np.uint8], det: Detection) -> None:
    color = _color_for_method(det.method)
    if det.polygon is not None and len(det.polygon) >= 3:
        pts = np.asarray(det.polygon, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(canvas, [pts], isClosed=True, color=color, thickness=2, lineType=cv2.LINE_AA)
    else:
        cv2.rectangle(
            canvas,
            (det.box.x, det.box.y),
            (det.box.x2, det.box.y2),
            color,
            thickness=2,
        )

    label = f"{det.category.value} [{det.method}] {det.confidence:.2f}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.42
    thickness = 1
    (tw, th), baseline = cv2.getTextSize(label, font, scale, thickness)
    h, w = canvas.shape[:2]
    tx = max(0, min(w - tw - 6, det.box.x))
    ty = max(th + baseline + 4, det.box.y - 3)
    cv2.rectangle(
        canvas,
        (tx, ty - th - baseline - 3),
        (min(w, tx + tw + 6), ty + 2),
        color,
        thickness=-1,
    )
    cv2.putText(
        canvas,
        label,
        (tx + 3, ty - baseline),
        font,
        scale,
        (15, 20, 28),
        thickness,
        lineType=cv2.LINE_AA,
    )


def render_detection_overlay(
    image_rgb: NDArray[np.uint8],
    audit: RedactionAuditLog,
) -> NDArray[np.uint8]:
    """Return a non-mutating copy annotated with category + detector method badges (L-UI3)."""
    canvas = image_rgb.copy()
    for det in audit.detections:
        _draw_single_annotation(canvas, det)
    return canvas


def build_detection_rows(audit: RedactionAuditLog) -> list[dict[str, Any]]:
    """Build UI-ready, secret-free detection rows from a RedactionAuditLog."""
    return [
        {
            "Category": det.category.value,
            "Detector": det.method,
            "Confidence": round(float(det.confidence), 4),
            "Region": f"x={det.box.x}, y={det.box.y}, {det.box.width}x{det.box.height}",
            "Oriented": "Yes"
            if (det.category != DetectionType.FACE and det.polygon is not None)
            else "Box",
        }
        for det in audit.detections
    ]


def build_stage_timing_rows(audit: RedactionAuditLog) -> dict[str, float]:
    """Return ordered per-stage latency dictionary (ms) excluding aggregate total."""
    t = audit.timings_ms
    return {
        "1. Prep": round(t.prep, 2),
        "2. OCR": round(t.ocr, 2),
        "3. Rules & Neighbors": round(t.rules, 2),
        "4. Vision / AI Fields": round(t.multimodal, 2),
        "5. Faces & QR": round(t.faces_qr, 2),
        "6. Masking": round(t.masking, 2),
        "7. Zero-Leak Verify": round(t.verification, 2),
    }


def build_yolo_class_rows(metrics: dict[str, Any]) -> list[dict[str, Any]]:
    """Build per-class holdout Precision, Recall, and mAP table from YOLO26 metrics.json."""
    base_cls = metrics.get("baseline_holdout", {}).get("per_class", {})
    ft_cls = metrics.get("finetuned_holdout", {}).get("per_class", {})
    rows: list[dict[str, Any]] = []
    for name, vals in ft_cls.items():
        base_map = float(base_cls.get(name, {}).get("map50", 0.0))
        rows.append(
            {
                "Field Class": name,
                "Baseline mAP@50": round(base_map, 4),
                "YOLO26 Precision": round(float(vals.get("precision", 0.0)), 4),
                "YOLO26 Recall": round(float(vals.get("recall", 0.0)), 4),
                "YOLO26 mAP@50": round(float(vals.get("map50", 0.0)), 4),
                "YOLO26 mAP@50-95": round(float(vals.get("map50_95", 0.0)), 4),
            }
        )
    return rows


def _render_synthetic_env_preset() -> NDArray[np.uint8]:
    """Render a synthetic dark-mode .env demo showing value-only label preservation."""
    img = Image.new("RGB", (920, 380), (24, 28, 36))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=22)
    lines = (
        ("# Synthetic .env Config (Zero Real Secrets)", (140, 155, 175)),
        ("AWS_ACCESS_KEY_ID=AKIAIOSFODNN7EXAMPLE", (228, 234, 244)),
        ("GITHUB_CLIENT_SECRET=ghs_demo99482716543210abcdef", (228, 234, 244)),
        ("STRIPE_API_KEY=sk_test_fakekey1234567890abcdef", (228, 234, 244)),
        ("DB_PASSWORD=vL5!tG8yH3wN", (228, 234, 244)),
        ("DATABASE_URL=postgres://appuser:DemoPass99@db.local:5432/app", (228, 234, 244)),
    )
    for idx, (txt, color) in enumerate(lines):
        draw.text((36, 36 + idx * 52), txt, fill=color, font=font)
    return np.asarray(img, dtype=np.uint8)


def load_demo_presets() -> dict[str, tuple[str, NDArray[np.uint8]]]:
    """Render deterministic synthetic demo screenshots in memory (never real PII)."""
    presets: dict[str, tuple[str, NDArray[np.uint8]]] = {}
    for key, label, sample_idx, allow_rot in _PRESET_SAMPLES:
        sample = generate_benchmark_sample(sample_idx, seed=2026, allow_rotation=allow_rot)
        presets[key] = (label, sample.image_rgb)
    presets["env_dark"] = (
        "Dark-Mode .env Config (Label-Preserving Secret Slicing)",
        _render_synthetic_env_preset(),
    )
    return presets


def load_json_if_exists(path: Path) -> dict[str, Any] | None:
    """Load an optional metrics or benchmark JSON report cleanly."""
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None
