"""Unit and integration tests for disjoint synthetic benchmarking (T-011)."""

from __future__ import annotations

import json

import numpy as np
from training.generate_layout_corpus import SPLIT_POOLS

from pii_redactor.benchmark import (
    _BENCH_CITIES,
    _BENCH_ORGS,
    _BENCH_PERSONS,
    _BENCH_SECRETS,
    _BENCH_STREETS,
    _boxes_match,
    evaluate_benchmark,
    format_report,
    generate_benchmark_suite,
)
from pii_redactor.models import BoundingBox, DetectionType, RedactionAuditLog, StageTimingMs
from pii_redactor.pipeline import PipelineMode, PipelineResult, RedactionPipeline


def test_benchmark_pools_disjoint_from_training_l_bm1() -> None:
    train_persons = {
        f"{fn} {ln}"
        for pool in SPLIT_POOLS.values()
        for fn in pool.first_names
        for ln in pool.last_names
    }
    train_streets = {s for pool in SPLIT_POOLS.values() for s in pool.streets}
    train_cities = {c for pool in SPLIT_POOLS.values() for c in pool.cities_pins}
    train_orgs = {o for pool in SPLIT_POOLS.values() for o in pool.orgs}
    train_secrets = {sec for pool in SPLIT_POOLS.values() for sec in pool.secrets}

    assert set(_BENCH_PERSONS).isdisjoint(train_persons)
    assert set(_BENCH_STREETS).isdisjoint(train_streets)
    assert set(_BENCH_CITIES).isdisjoint(train_cities)
    assert set(_BENCH_ORGS).isdisjoint(train_orgs)
    assert set(_BENCH_SECRETS).isdisjoint(train_secrets)

    samples = generate_benchmark_suite(count=4, seed=42, allow_rotation=True)
    assert len(samples) == 4
    assert {s.template for s in samples} == {"kyc_card", "dev_creds", "bank_portal", "mobile_upi"}
    assert {s.theme for s in samples} == {"light", "dark"}
    assert any(abs(s.angle_deg) > 1.0 for s in samples)
    assert any(
        any(gt.category == DetectionType.QR_CODE for gt in s.ground_truth) for s in samples
    )


def test_coverage_box_matching_and_pixel_leak_detection_l_bm2_l_bm3() -> None:
    gt_box = BoundingBox(x=100, y=100, width=200, height=22)
    # Tight merged prediction -> match
    assert _boxes_match(gt_box, BoundingBox(x=104, y=98, width=190, height=26))[0] is True
    # Sub-token box covering portion without being oversized -> match via coverage
    assert _boxes_match(gt_box, BoundingBox(x=100, y=100, width=100, height=22))[0] is True
    # Oversized catch-all box (> 4x GT area) -> rejected
    assert _boxes_match(gt_box, BoundingBox(x=0, y=0, width=600, height=300))[0] is False

    samples = generate_benchmark_suite(count=2, seed=101, allow_rotation=False)

    class _SilentMissPipeline:
        """Simulates verifier claiming zero_leak=True without masking GT pixels (L-BM3)."""

        def redact(self, source: np.ndarray) -> PipelineResult:
            h, w = source.shape[:2]
            return PipelineResult(
                sanitized_rgb=source.copy(),
                audit=RedactionAuditLog(
                    image_width=w,
                    image_height=h,
                    counts={},
                    detections=(),
                    timings_ms=StageTimingMs(),
                    zero_leak_passed=True,
                    residual_leaks_count=0,
                ),
            )

    rep = evaluate_benchmark(_SilentMissPipeline(), samples, mode_label="silent_miss", warmup=True)
    assert rep.verifier_pass_rate == 1.0
    assert rep.true_pixel_leak_rate > 0.5
    assert rep.overall.fn > 0


def test_evaluate_benchmark_real_fast_pipeline_l_bm4() -> None:
    samples = generate_benchmark_suite(count=2, seed=77, allow_rotation=False)
    pipeline = RedactionPipeline(mode=PipelineMode.FAST)
    report = evaluate_benchmark(pipeline, samples, mode_label="fast", warmup=True)

    assert report.num_images == 2
    assert report.overall.tp > 0
    assert report.cold_start_ms > 0.0
    assert report.p50_ms > 0.0
    assert report.p95_ms >= report.p50_ms

    rendered = format_report(report)
    assert "Benchmark (fast, n=2)" in rendered
    assert "true_pixel_leak=" in rendered

    dumped = json.dumps(report.to_dict())
    # Audit/benchmark JSON must never echo secret values from pools
    for sec in _BENCH_SECRETS:
        assert sec not in dumped
