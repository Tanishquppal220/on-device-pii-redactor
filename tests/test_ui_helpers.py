"""Tests for pure UI helpers, privacy guards, and Streamlit AppTest smoke run (T-012)."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from pii_redactor.models import (
    BoundingBox,
    Detection,
    DetectionType,
    RedactionAuditLog,
    StageTimingMs,
)
from pii_redactor.ui_helpers import (
    GOV_ID_PRESET_NOTICE,
    REDACTION_STYLE_OPTIONS,
    VERIFY_MODE_OPTIONS,
    build_detection_rows,
    build_stage_timing_rows,
    build_yolo_class_rows,
    decode_image_bytes,
    encode_png_bytes,
    load_demo_presets,
    load_json_if_exists,
    render_detection_overlay,
)


def test_decode_and_encode_image_bytes_in_memory_l_ui2_l_ui3() -> None:
    rgba = Image.new("RGBA", (80, 60), (20, 40, 200, 128))
    buf = io.BytesIO()
    rgba.save(buf, format="PNG")
    decoded = decode_image_bytes(buf.getvalue())
    assert decoded.shape == (60, 80, 3)
    assert decoded.dtype == np.uint8

    roundtrip = encode_png_bytes(decoded)
    decoded_again = decode_image_bytes(roundtrip)
    assert np.array_equal(decoded, decoded_again)

    with pytest.raises(ValueError, match="empty"):
        decode_image_bytes(b"")
    with pytest.raises(ValueError, match="Unable to decode"):
        decode_image_bytes(b"not-an-image")


def test_render_detection_overlay_is_non_mutating_and_secret_free_l_ui3() -> None:
    canvas = np.zeros((200, 300, 3), dtype=np.uint8)
    original_copy = canvas.copy()
    audit = RedactionAuditLog(
        image_width=300,
        image_height=200,
        counts={DetectionType.AADHAAR: 1, DetectionType.PERSON: 1},
        detections=(
            Detection(
                category=DetectionType.AADHAAR,
                method="verhoeff",
                box=BoundingBox(x=20, y=50, width=120, height=24),
                confidence=0.99,
                polygon=((20, 50), (140, 50), (140, 74), (20, 74)),
            ),
            Detection(
                category=DetectionType.PERSON,
                method="layoutlmv3_onnx",
                box=BoundingBox(x=20, y=100, width=100, height=22),
                confidence=0.98,
            ),
            Detection(
                category=DetectionType.PAN,
                method="yolo26_id_onnx",
                box=BoundingBox(x=20, y=140, width=110, height=22),
                confidence=0.95,
            ),
        ),
        timings_ms=StageTimingMs(prep=12.3, ocr=450.1, total=500.0),
        zero_leak_passed=True,
        residual_leaks_count=0,
    )

    annotated = render_detection_overlay(canvas, audit)
    assert np.array_equal(canvas, original_copy)
    assert np.any(annotated > 0)

    rows = build_detection_rows(audit)
    assert len(rows) == 3
    assert rows[0]["Category"] == "AADHAAR"
    assert rows[0]["Detector"] == "verhoeff"
    assert rows[1]["Oriented"] == "Box"
    assert rows[2]["Detector"] == "yolo26_id_onnx"

    timings = build_stage_timing_rows(audit)
    assert timings["1. Prep"] == 12.3
    assert timings["2. OCR"] == 450.1
    assert "4. Vision / AI Fields" in timings


def test_load_demo_presets_and_metrics_loader_l_ui1(tmp_path: Path) -> None:
    presets = load_demo_presets()
    assert set(presets.keys()) == {"kyc_card", "mobile_upi", "bank_portal", "env_dark"}
    for label, arr in presets.values():
        assert isinstance(label, str) and len(label) > 5
        assert arr.ndim == 3 and arr.shape[2] == 3

    missing = load_json_if_exists(tmp_path / "missing.json")
    assert missing is None

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not-json", encoding="utf-8")
    assert load_json_if_exists(bad_json) is None

    yolo_metrics = load_json_if_exists(Path("docs/artifacts/yolo26/metrics.json"))
    assert yolo_metrics is not None
    class_rows = build_yolo_class_rows(yolo_metrics)
    assert any(row["Field Class"] == "PHOTO" and row["YOLO26 mAP@50"] > 0.8 for row in class_rows)

    assert set(REDACTION_STYLE_OPTIONS.keys()) == {"placeholder", "black"}
    assert set(VERIFY_MODE_OPTIONS.keys()) == {False, True}
    assert "YOLO26n" in GOV_ID_PRESET_NOTICE and "Aadhaar" in GOV_ID_PRESET_NOTICE


def test_streamlit_app_smoke_run_no_exceptions() -> None:
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parent.parent / "src" / "pii_redactor" / "ui_app.py"
    at = AppTest.from_file(app_path, default_timeout=45)
    at.run(timeout=45)
    assert not at.exception
    assert len(at.title) == 1
    assert "On-Device Visual PII" in at.title[0].value
    radio_labels = {r.label for r in at.sidebar.radio}
    assert {"Replacement Style", "Zero-Leak Verification"} <= radio_labels
    assert any("YOLO26n" in info.value for info in at.info)
