"""Unit tests for the secret-free batch viva validation image selector."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from PIL import Image
from scripts.select_viva_images import (
    VivaCandidate,
    archive_unselected_images,
    infer_source_group,
    score_viva_candidate,
    select_diverse_top_k,
)

from pii_redactor.models import (
    BoundingBox,
    Detection,
    DetectionType,
    RedactionAuditLog,
    StageTimingMs,
)


def _det(cat: DetectionType, method: str, conf: float = 0.92, x: int = 10) -> Detection:
    return Detection(
        category=cat,
        method=method,
        box=BoundingBox(x=x, y=10, width=80, height=24),
        confidence=conf,
    )


def _audit(
    detections: tuple[Detection, ...],
    *,
    zero_leak: bool = True,
    residual: int = 0,
    total_ms: float = 2500.0,
) -> RedactionAuditLog:
    counts: dict[DetectionType, int] = {}
    for d in detections:
        counts[d.category] = counts.get(d.category, 0) + 1
    return RedactionAuditLog(
        image_width=640,
        image_height=640,
        counts=counts,
        detections=detections,
        timings_ms=StageTimingMs(total=total_ms),
        zero_leak_passed=zero_leak,
        residual_leaks_count=residual,
    )


def test_infer_source_group() -> None:
    assert infer_source_group("adhaar_pan_8i10k_000253.jpg") == "adhaar_pan"
    assert infer_source_group("midv500_00012.jpg") == "midv500"
    assert infer_source_group("pan_1.8k_jyaxt_0001.jpg") == "pan"
    assert infer_source_group("pii_detection_5q42u_jbbmc_001.jpg") == "pii_detection"
    assert infer_source_group("custom_card.png") == "other"


def test_score_rejects_leaks_and_sparse_images() -> None:
    dets = (
        _det(DetectionType.PERSON, "yolo26_id_onnx"),
        _det(DetectionType.AADHAAR, "verhoeff", x=100),
        _det(DetectionType.FACE, "blazeface", x=200),
    )
    leaked = _audit(dets, zero_leak=False, residual=1)
    assert score_viva_candidate(leaked) == (False, 0.0)

    sparse = _audit(dets[:2], zero_leak=True, residual=0)
    assert score_viva_candidate(sparse) == (False, 0.0)


def test_score_rewards_multi_layer_diversity() -> None:
    single_layer = _audit(
        (
            _det(DetectionType.PERSON, "layoutlmv3_onnx", x=10),
            _det(DetectionType.PERSON, "layoutlmv3_onnx", x=100),
            _det(DetectionType.PERSON, "layoutlmv3_onnx", x=200),
        )
    )
    multi_layer = _audit(
        (
            _det(DetectionType.PERSON, "yolo26_id_onnx", x=10),
            _det(DetectionType.AADHAAR, "verhoeff", x=100),
            _det(DetectionType.FACE, "yolo26_id_onnx", x=200),
            _det(DetectionType.ADDRESS, "layoutlmv3_onnx", x=300),
        )
    )
    ok_single, s_single = score_viva_candidate(single_layer)
    ok_multi, s_multi = score_viva_candidate(multi_layer)
    assert ok_single and ok_multi
    assert s_multi > s_single


def test_select_diverse_top_k_covers_all_source_groups() -> None:
    def _cand(name: str, group: str, score: float, cats: dict[str, int]) -> VivaCandidate:
        return VivaCandidate(
            filename=name,
            source_group=group,
            image_width=640,
            image_height=640,
            zero_leak_passed=True,
            residual_leaks_count=0,
            detection_count=sum(cats.values()),
            unique_categories=len(cats),
            unique_methods=3,
            counts=cats,
            methods=("yolo26_id_onnx", "verhoeff", "layoutlmv3_onnx"),
            mean_confidence=0.92,
            total_ms=2000.0,
            eligible=True,
            score=score,
        )

    pool = [
        _cand("pii_1.jpg", "pii_detection", 99.0, {"PERSON": 2, "FACE": 1}),
        _cand("pii_2.jpg", "pii_detection", 98.0, {"PERSON": 2, "FACE": 1}),
        _cand("pii_3.jpg", "pii_detection", 97.0, {"PERSON": 2, "FACE": 1}),
        _cand("pii_4.jpg", "pii_detection", 96.0, {"PERSON": 2, "FACE": 1}),
        _cand("pii_5.jpg", "pii_detection", 95.0, {"PERSON": 2, "FACE": 1}),
        _cand("pii_6.jpg", "pii_detection", 94.0, {"PERSON": 2, "FACE": 1}),
        _cand("aadhaar_1.jpg", "adhaar_pan", 85.0, {"AADHAAR": 1, "PERSON": 1, "FACE": 1}),
        _cand("pan_1.jpg", "pan", 82.0, {"PAN": 1, "PERSON": 1, "SIGNATURE": 1}),
        _cand("midv_1.jpg", "midv500", 80.0, {"PASSPORT": 1, "PERSON": 1, "DOB": 1}),
    ]
    chosen = select_diverse_top_k(pool, top_k=6)
    assert len(chosen) == 6
    groups = {c.source_group for c in chosen}
    assert {"pii_detection", "adhaar_pan", "pan", "midv500"}.issubset(groups)
    # Must not contain any raw text attribute anywhere in serialized metadata.
    serialized = json.dumps([asdict(c) for c in chosen])
    assert '"text"' not in serialized


def test_archive_unselected_images_keeps_only_top_k(tmp_path: Path) -> None:
    images_dir = tmp_path / "images"
    archive_dir = tmp_path / "images_archive"
    images_dir.mkdir()
    for name in ("a.jpg", "b.jpg", "c.jpg", "d.jpg"):
        Image.new("RGB", (32, 32), (200, 200, 200)).save(images_dir / name)

    moved = archive_unselected_images(images_dir, {"a.jpg", "c.jpg"}, archive_dir)
    assert moved == 2
    assert sorted(p.name for p in images_dir.iterdir()) == ["a.jpg", "c.jpg"]
    assert sorted(p.name for p in archive_dir.iterdir()) == ["b.jpg", "d.jpg"]
