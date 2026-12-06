"""End-to-end tests for RedactionPipeline, cross-layer dedup, remediation, and CLI."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFont
from typer.testing import CliRunner

from pii_redactor import PipelineMode, RedactionPipeline
from pii_redactor.cli import app
from pii_redactor.detectors import verhoeff_compute_check_digit
from pii_redactor.models import BoundingBox, Detection, DetectionType, TextLine
from pii_redactor.ocr import RapidOCRBackend
from pii_redactor.pipeline import _deduplicate_detections
from pii_redactor.prep import PreparedImage, load_and_prepare
from pii_redactor.verifier import VerificationResult


def _make_qr_rgb(payload: str) -> NDArray[np.uint8]:
    enc = cv2.QRCodeEncoder.create()
    raw = np.asarray(enc.encode(payload), dtype=np.uint8)
    big = cv2.resize(raw, (raw.shape[1] * 5, raw.shape[0] * 5), interpolation=cv2.INTER_NEAREST)
    bordered = cv2.copyMakeBorder(big, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
    return np.asarray(cv2.cvtColor(bordered, cv2.COLOR_GRAY2RGB), dtype=np.uint8)


def test_cli_end_to_end_redacts_and_emits_secret_free_audit_l_pl1_l_pl4(tmp_path: Path) -> None:
    aadhaar = "23415678901" + verhoeff_compute_check_digit("23415678901")
    spaced_aadhaar = f"{aadhaar[:4]} {aadhaar[4:8]} {aadhaar[8:]}"

    img = Image.new("RGB", (820, 340), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=26)
    draw.text((30, 30), f"Aadhaar: {spaced_aadhaar}", fill=(10, 10, 10), font=font)
    draw.text((30, 95), "PAN: ABCPE1234F", fill=(10, 10, 10), font=font)
    draw.text((30, 160), "Password: DemoSecret77!", fill=(10, 10, 10), font=font)
    draw.text((30, 225), "Invoice Status: Approved", fill=(10, 10, 10), font=font)

    canvas = np.asarray(img, dtype=np.uint8).copy()
    qr = _make_qr_rgb("upi://pay?pa=e2e@bank")
    qh, qw = qr.shape[:2]
    canvas[30 : 30 + qh, 580 : 580 + qw] = qr

    in_path = tmp_path / "screen.png"
    out_path = tmp_path / "screen_redacted.png"
    audit_path = tmp_path / "audit.json"
    Image.fromarray(canvas, mode="RGB").save(in_path)

    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            str(in_path),
            "--out",
            str(out_path),
            "--audit",
            str(audit_path),
            "--mode",
            "fast",
        ],
    )
    assert res.exit_code == 0, res.output
    assert out_path.is_file()
    assert audit_path.is_file()

    audit_raw = audit_path.read_text(encoding="utf-8")
    # Zero raw secrets allowed anywhere in audit JSON or CLI stdout.
    for secret in (aadhaar, "2341", "ABCPE1234F", "DemoSecret77!"):
        assert secret not in audit_raw
        assert secret not in res.output

    audit_data = json.loads(audit_raw)
    assert audit_data["zero_leak_passed"] is True
    assert audit_data["residual_leaks_count"] == 0
    assert audit_data["counts"]["AADHAAR"] == 1
    assert audit_data["counts"]["PAN"] == 1
    assert audit_data["counts"]["PASSWORD"] == 1
    assert audit_data["counts"]["QR_CODE"] == 1

    # Non-sensitive UI text remains readable in output image.
    post_words = RapidOCRBackend().extract_words(load_and_prepare(out_path))
    post_joined = " ".join(w.text for w in post_words)
    assert "Approved" in post_joined
    assert "DemoSecret77" not in post_joined


def test_cross_layer_dedup_prioritizes_rules_and_preserves_visual_faces_l_pl2() -> None:
    box = BoundingBox(x=50, y=50, width=160, height=24)
    d_ner = Detection(
        category=DetectionType.PERSON, method="layoutlmv3_onnx", box=box, confidence=0.99
    )
    d_nbr = Detection(
        category=DetectionType.PASSWORD, method="label_neighbor", box=box, confidence=0.92
    )
    d_rule = Detection(
        category=DetectionType.API_KEY, method="api_key_prefix", box=box, confidence=0.95
    )
    # Visual face overlapping text box must NOT be suppressed.
    d_face = Detection(
        category=DetectionType.FACE,
        method="blazeface",
        box=BoundingBox(x=40, y=40, width=180, height=180),
        confidence=0.90,
    )

    deduped = _deduplicate_detections([d_ner, d_nbr, d_rule, d_face])
    assert len(deduped) == 2
    assert {d.category for d in deduped} == {DetectionType.API_KEY, DetectionType.FACE}


def test_cli_full_mode_missing_model_and_inplace_guard_l_pl3_l_pl4(tmp_path: Path) -> None:
    in_path = tmp_path / "shot.png"
    Image.new("RGB", (200, 120), (245, 245, 245)).save(in_path)
    original_bytes = in_path.read_bytes()

    runner = CliRunner()
    # Overwrite without --in-place must fail with code 2 and leave source untouched.
    overwrite_res = runner.invoke(app, [str(in_path), "--out", str(in_path)])
    assert overwrite_res.exit_code == 2
    assert in_path.read_bytes() == original_bytes

    # --mode full with missing LayoutLMv3 bundle must fail loudly (exit code 2).
    full_res = runner.invoke(
        app,
        [str(in_path), "--mode", "full", "--model-dir", str(tmp_path / "missing_bundle")],
    )
    assert full_res.exit_code == 2


def test_pipeline_remediation_and_fail_loud_on_residual_leak_l_pl1(tmp_path: Path) -> None:
    class _FakeNER:
        @property
        def name(self) -> str:
            return "layoutlmv3_onnx"

        def detect(self, prepared: PreparedImage, lines: Sequence[TextLine]) -> list[Detection]:
            del prepared, lines
            return []

    class _FakeFace:
        @property
        def name(self) -> str:
            return "blazeface"

        def detect_faces(
            self, prepared: PreparedImage, *, angle_deg: float = 0.0
        ) -> list[Detection]:
            del prepared, angle_deg
            return []

    # 1. Verify remediation pass triggers and clears a residual leak.
    img_path = tmp_path / "sample.png"
    Image.new("RGB", (240, 120), (245, 245, 245)).save(img_path)

    pipeline = RedactionPipeline(
        ocr_backend=RapidOCRBackend(),
        ner_backend=_FakeNER(),
        face_backend=_FakeFace(),
        mode=PipelineMode.AUTO,
    )
    verify_calls = 0
    residual_det = Detection(
        category=DetectionType.PIN,
        method="label_neighbor",
        box=BoundingBox(x=40, y=40, width=60, height=20),
        confidence=0.91,
    )

    def _remediating_verify(_: NDArray[np.uint8]) -> VerificationResult:
        nonlocal verify_calls
        verify_calls += 1
        if verify_calls == 1:
            return VerificationResult(
                passed=False, residual_count=1, residual_detections=(residual_det,)
            )
        return VerificationResult(passed=True, residual_count=0, residual_detections=())

    pipeline._run_verify = _remediating_verify  # type: ignore[method-assign]
    result = pipeline.redact(img_path)
    assert verify_calls == 2
    assert result.audit.zero_leak_passed is True
    assert tuple(int(c) for c in result.sanitized_rgb[50, 60]) == (0, 0, 0)

    # 2. Verify pipeline reports zero_leak_passed=False if leak persists after remediation.
    def _always_leaking(_: NDArray[np.uint8]) -> VerificationResult:
        return VerificationResult(
            passed=False, residual_count=1, residual_detections=(residual_det,)
        )

    pipeline._run_verify = _always_leaking  # type: ignore[method-assign]
    failed_res = pipeline.redact(img_path)
    assert failed_res.audit.zero_leak_passed is False
    assert failed_res.audit.residual_leaks_count == 1
