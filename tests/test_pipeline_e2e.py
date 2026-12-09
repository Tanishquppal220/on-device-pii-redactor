"""End-to-end tests for RedactionPipeline, cross-layer dedup, remediation, and CLI."""

from __future__ import annotations

import json
import sys
import time
import types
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
from pii_redactor.masking import RedactionStyle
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

    # 1. Verify remediation pass triggers and clears a residual leak (BLACK_BOX and PLACEHOLDER).
    img_path = tmp_path / "sample.png"
    Image.new("RGB", (240, 120), (245, 245, 245)).save(img_path)

    pipeline = RedactionPipeline(
        ocr_backend=RapidOCRBackend(),
        ner_backend=_FakeNER(),
        face_backend=_FakeFace(),
        mode=PipelineMode.AUTO,
        style=RedactionStyle.BLACK_BOX,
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

    # Also verify default PLACEHOLDER overwrites background cleanly during remediation.
    placeholder_pipe = RedactionPipeline(
        ocr_backend=RapidOCRBackend(),
        ner_backend=_FakeNER(),
        face_backend=_FakeFace(),
        mode=PipelineMode.AUTO,
    )
    verify_calls = 0
    placeholder_pipe._run_verify = _remediating_verify  # type: ignore[method-assign]
    placeholder_res = placeholder_pipe.redact(img_path)
    assert verify_calls == 2
    assert placeholder_res.audit.zero_leak_passed is True
    assert tuple(int(c) for c in placeholder_res.sanitized_rgb[50, 60]) != (245, 245, 245)

    # 2. Verify pipeline reports zero_leak_passed=False if leak persists after remediation.
    def _always_leaking(_: NDArray[np.uint8]) -> VerificationResult:
        return VerificationResult(
            passed=False, residual_count=1, residual_detections=(residual_det,)
        )

    pipeline._run_verify = _always_leaking  # type: ignore[method-assign]
    failed_res = pipeline.redact(img_path)
    assert failed_res.audit.zero_leak_passed is False
    assert failed_res.audit.residual_leaks_count == 1


def test_pipeline_placeholder_vision_detector_and_fast_verify_latency(tmp_path: Path) -> None:
    class _FakeFace:
        @property
        def name(self) -> str:
            return "blazeface"

        def detect_faces(
            self, prepared: PreparedImage, *, angle_deg: float = 0.0
        ) -> list[Detection]:
            del prepared, angle_deg
            return []

    class _FakeVision:
        @property
        def name(self) -> str:
            return "yolo26_id_onnx"

        def is_available(self) -> bool:
            return True

        def detect(self, prepared: PreparedImage) -> list[Detection]:
            del prepared
            return [
                Detection(
                    category=DetectionType.PERSON,
                    method=self.name,
                    box=BoundingBox(x=40, y=130, width=180, height=28),
                    confidence=0.93,
                )
            ]

    class _SlowNER:
        @property
        def name(self) -> str:
            return "layoutlmv3_onnx"

        def detect(self, prepared: PreparedImage, lines: Sequence[TextLine]) -> list[Detection]:
            del prepared, lines
            time.sleep(0.05)
            return []

    img = Image.new("RGB", (840, 420), (22, 26, 34))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=24)
    draw.text((40, 40), "Password: DemoSecret88", fill=(230, 236, 244), font=font)
    draw.text((40, 132), "Arjun Verma", fill=(230, 236, 244), font=font)
    draw.text((40, 220), "Status: Healthy", fill=(200, 210, 220), font=font)
    img_path = tmp_path / "dark_env.png"
    img.save(img_path)

    ocr = RapidOCRBackend()
    # Warm up OCR engine once.
    ocr.extract_words(load_and_prepare(img_path))

    fast_pipe = RedactionPipeline(
        ocr_backend=ocr,
        ner_backend=_SlowNER(),
        face_backend=_FakeFace(),
        vision_detector=_FakeVision(),
        mode=PipelineMode.AUTO,
        style=RedactionStyle.PLACEHOLDER,
        strict_verify=False,
    )
    strict_pipe = RedactionPipeline(
        ocr_backend=ocr,
        ner_backend=_SlowNER(),
        face_backend=_FakeFace(),
        vision_detector=_FakeVision(),
        mode=PipelineMode.AUTO,
        style=RedactionStyle.PLACEHOLDER,
        strict_verify=True,
    )

    fast_res = fast_pipe.redact(img_path)
    strict_res = strict_pipe.redact(img_path)

    assert fast_res.audit.zero_leak_passed is True
    assert strict_res.audit.zero_leak_passed is True
    assert fast_res.audit.counts.get(DetectionType.PERSON, 0) >= 1
    assert fast_res.audit.counts.get(DetectionType.PASSWORD, 0) >= 1
    assert fast_res.audit.timings_ms.verification < strict_res.audit.timings_ms.verification

    # Ensure CLI flags --style and --strict-verify are wired cleanly and execute end-to-end.
    import pytest

    class _NoopFaceDetector:
        def __init__(self, *args: object, **kwargs: object) -> None:
            del args, kwargs

        @property
        def name(self) -> str:
            return "noop_face"

        def detect_faces(
            self, prepared: PreparedImage, *, angle_deg: float = 0.0
        ) -> list[Detection]:
            del prepared, angle_deg
            return []

    mp = pytest.MonkeyPatch()
    mp.setattr("pii_redactor.pipeline.AdaptiveFaceDetector", _NoopFaceDetector)
    try:
        runner = CliRunner()
        black_out = tmp_path / "cli_black.png"
        black_audit = tmp_path / "cli_black_audit.json"
        res_black = runner.invoke(
            app,
            [
                str(img_path),
                "--out",
                str(black_out),
                "--audit",
                str(black_audit),
                "--mode",
                "fast",
                "--style",
                "black",
            ],
        )
        assert res_black.exit_code == 0, res_black.output
        assert json.loads(black_audit.read_text(encoding="utf-8"))["zero_leak_passed"] is True

        placeholder_out = tmp_path / "cli_placeholder.png"
        res_ph = runner.invoke(
            app,
            [
                str(img_path),
                "--out",
                str(placeholder_out),
                "--mode",
                "fast",
                "--style",
                "placeholder",
                "--strict-verify",
            ],
        )
        assert res_ph.exit_code == 0, res_ph.output
    finally:
        mp.undo()


def test_pipeline_auto_enables_yolo26_when_available_and_skips_in_fast_mode(
    tmp_path: Path,
) -> None:
    class _FakeFace:
        @property
        def name(self) -> str:
            return "noop_face"

        def detect_faces(
            self, prepared: PreparedImage, *, angle_deg: float = 0.0
        ) -> list[Detection]:
            del prepared, angle_deg
            return []

    class _FakeNER:
        @property
        def name(self) -> str:
            return "fake_ner"

        def detect(self, prepared: PreparedImage, lines: Sequence[TextLine]) -> list[Detection]:
            del prepared, lines
            return []

    created_dirs: list[Path] = []

    class _FakeYOLO26:
        def __init__(self, model_dir: Path | str = Path("models/id_field_yolo26")) -> None:
            self._dir = Path(model_dir)
            created_dirs.append(self._dir)

        @property
        def name(self) -> str:
            return "yolo26_id_onnx"

        def is_available(self) -> bool:
            return (self._dir / "model.onnx").is_file()

        def detect(self, prepared: PreparedImage) -> list[Detection]:
            del prepared
            return []

    fake_mod = types.ModuleType("pii_redactor.detectors.vision_fields")
    fake_mod.YOLO26IDDetector = _FakeYOLO26  # type: ignore[attr-defined]

    import pytest

    mp = pytest.MonkeyPatch()
    mp.setitem(sys.modules, "pii_redactor.detectors.vision_fields", fake_mod)
    try:
        missing_dir = tmp_path / "missing_yolo"
        pipe_missing = RedactionPipeline(
            ocr_backend=RapidOCRBackend(),
            ner_backend=_FakeNER(),
            face_backend=_FakeFace(),
            mode=PipelineMode.AUTO,
            vision_model_dir=missing_dir,
        )
        assert pipe_missing._vision_detector is None

        ready_dir = tmp_path / "ready_yolo"
        ready_dir.mkdir()
        (ready_dir / "model.onnx").write_bytes(b"fake")

        pipe_auto = RedactionPipeline(
            ocr_backend=RapidOCRBackend(),
            ner_backend=_FakeNER(),
            face_backend=_FakeFace(),
            mode=PipelineMode.AUTO,
            vision_model_dir=ready_dir,
        )
        assert isinstance(pipe_auto._vision_detector, _FakeYOLO26)
        assert created_dirs[-1] == ready_dir

        pipe_fast = RedactionPipeline(
            ocr_backend=RapidOCRBackend(),
            ner_backend=_FakeNER(),
            face_backend=_FakeFace(),
            mode=PipelineMode.FAST,
            vision_model_dir=ready_dir,
        )
        assert pipe_fast._vision_detector is None
    finally:
        mp.undo()
