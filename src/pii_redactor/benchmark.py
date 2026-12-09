"""Disjoint synthetic UI screenshot benchmark generator and evaluator (T-011)."""

from __future__ import annotations

import json
import math
import random
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFont

from pii_redactor.detectors.checksums import luhn_validate, verhoeff_validate
from pii_redactor.detectors.multimodal import LayoutLMv3Detector
from pii_redactor.models import BoundingBox, Detection, DetectionType, Point2D, Polygon
from pii_redactor.pipeline import PipelineMode, PipelineResult, RedactionPipeline

# Strictly disjoint entity pools from training/generate_layout_corpus.py (L-BM1).
_BENCH_PERSONS: tuple[str, ...] = (
    "Devansh Chawla",
    "Shruti Saxena",
    "Kabir Ahluwalia",
    "Nidhi Bhardwaj",
    "Raghav Trivedi",
    "Pallavi Ghosh",
)
_BENCH_STREETS: tuple[str, ...] = (
    "14 Connaught Place, Block C",
    "82 Golf Course Extension Road",
    "7B Boat Club Enclave",
    "29 Civil Station, MG Marg",
)
_BENCH_CITIES: tuple[str, ...] = (
    "New Delhi 110001",
    "Gurugram 122002",
    "Bhopal 462016",
    "Prayagraj 211001",
)
_BENCH_ORGS: tuple[str, ...] = (
    "Sutlej Capital Ltd",
    "Mandovi Cloud Payments",
    "Godawari Health Tech",
    "Aravalli MicroBank",
)
_BENCH_SECRETS: tuple[str, ...] = (
    "kW8#tP3nQ9vL",
    "mR4!xB7cZ2yN",
    "pJ6$hD5wK8qT",
    "nV9@zF2mL4sR",
)
_BENCH_EMAIL_USERS: tuple[str, ...] = (
    "devansh.chawla",
    "shruti.saxena",
    "kabir.ahluwalia",
    "nidhi.bhardwaj",
)
_BENCH_PHONES: tuple[str, ...] = (
    "+91 98201 44512",
    "+91 98114 77320",
    "+91 97654 31890",
    "+91 99102 65841",
)
_BENCH_PANS: tuple[str, ...] = (
    "ABCPB4821K",
    "QWERC9104M",
    "XYZPH7352N",
    "LMNPF2648R",
)

_CREDENTIAL_EQUIVALENTS: frozenset[DetectionType] = frozenset(
    {
        DetectionType.PASSWORD,
        DetectionType.API_KEY,
        DetectionType.CVV,
        DetectionType.PIN,
    }
)


@dataclass(frozen=True, slots=True)
class GroundTruthSpan:
    """Single planted ground-truth PII region or non-PII decoy on a benchmark image."""

    category: DetectionType
    box: BoundingBox
    polygon: Polygon
    is_decoy: bool = False


@dataclass(frozen=True, slots=True)
class BenchmarkSample:
    """Synthetic screenshot image alongside disjoint ground-truth regions."""

    sample_id: str
    template: str
    theme: str
    angle_deg: float
    image_rgb: NDArray[np.uint8]
    ground_truth: tuple[GroundTruthSpan, ...]


@dataclass(frozen=True, slots=True)
class CategoryMetrics:
    """Precision, recall, F1, and counts for a single DetectionType (or overall)."""

    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float


@dataclass(frozen=True, slots=True)
class BenchmarkReport:
    """Aggregated accuracy, zero-leak verification, pixel coverage, and latency summary."""

    mode: str
    num_images: int
    overall: CategoryMetrics
    per_category: dict[str, CategoryMetrics]
    verifier_pass_rate: float
    pixel_redaction_rate: float
    true_pixel_leak_rate: float
    cold_start_ms: float
    mean_ms: float
    p50_ms: float
    p95_ms: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize benchmark summary to plain JSON-safe primitives."""
        return {
            "mode": self.mode,
            "num_images": self.num_images,
            "overall": asdict(self.overall),
            "per_category": {k: asdict(v) for k, v in self.per_category.items()},
            "verifier_pass_rate": self.verifier_pass_rate,
            "pixel_redaction_rate": self.pixel_redaction_rate,
            "true_pixel_leak_rate": self.true_pixel_leak_rate,
            "cold_start_ms": self.cold_start_ms,
            "mean_ms": self.mean_ms,
            "p50_ms": self.p50_ms,
            "p95_ms": self.p95_ms,
        }


def _valid_verhoeff_aadhaar(rng: random.Random) -> str:
    prefix = f"{rng.randint(2, 9)}{rng.randint(100, 999)}{rng.randint(1000, 9999)}"
    for tail in range(1000, 9999):
        candidate = f"{prefix}{tail:04d}"
        if verhoeff_validate(candidate):
            return f"{candidate[:4]} {candidate[4:8]} {candidate[8:12]}"
    raise RuntimeError("Failed to find valid Verhoeff number")  # pragma: no cover


def _valid_luhn_card(rng: random.Random) -> str:
    prefix = f"4532{rng.randint(1000, 9999)}{rng.randint(1000, 9999)}"
    for tail in range(1000, 9999):
        candidate = f"{prefix}{tail:04d}"
        if luhn_validate(candidate):
            return f"{candidate[:4]} {candidate[4:8]} {candidate[8:12]} {candidate[12:16]}"
    raise RuntimeError("Failed to find valid Luhn number")  # pragma: no cover


def _make_qr_patch(
    payload: str, *, dark_mode: bool, scale: int = 4, border: int = 12
) -> NDArray[np.uint8]:
    enc = cv2.QRCodeEncoder.create()
    raw = np.asarray(enc.encode(payload), dtype=np.uint8)
    big = cv2.resize(
        raw, (raw.shape[1] * scale, raw.shape[0] * scale), interpolation=cv2.INTER_NEAREST
    )
    bordered = cv2.copyMakeBorder(
        big, border, border, border, border, cv2.BORDER_CONSTANT, value=255
    )
    rgb = np.asarray(cv2.cvtColor(bordered, cv2.COLOR_GRAY2RGB), dtype=np.uint8)
    return np.asarray(cv2.bitwise_not(rgb), dtype=np.uint8) if dark_mode else rgb


def _rotate_polygon(
    poly: Polygon, angle_deg: float, img_w: int, img_h: int
) -> Polygon:
    if abs(angle_deg) < 1e-3:
        return poly
    cx, cy = img_w / 2.0, img_h / 2.0
    rad = math.radians(-angle_deg)
    cos_a, sin_a = math.cos(rad), math.sin(rad)
    rotated: list[Point2D] = []
    for px, py in poly:
        rx = round(cx + (px - cx) * cos_a - (py - cy) * sin_a)
        ry = round(cy + (px - cx) * sin_a + (py - cy) * cos_a)
        rotated.append((max(0, min(img_w - 1, rx)), max(0, min(img_h - 1, ry))))
    return tuple(rotated)


def _draw_text_span(
    draw: ImageDraw.ImageDraw,
    text: str,
    x: int,
    y: int,
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
    color: tuple[int, int, int],
    img_w: int,
    img_h: int,
) -> tuple[BoundingBox, Polygon]:
    draw.text((x, y), text, fill=color, font=font)
    x1, y1, x2, y2 = draw.textbbox((x, y), text, font=font)
    cx1 = max(0, min(img_w - 1, round(x1) - 1))
    cy1 = max(0, min(img_h - 1, round(y1) - 1))
    cx2 = max(cx1 + 1, min(img_w, round(x2) + 1))
    cy2 = max(cy1 + 1, min(img_h, round(y2) + 1))
    box = BoundingBox(x=cx1, y=cy1, width=cx2 - cx1, height=cy2 - cy1)
    poly: Polygon = ((cx1, cy1), (cx2, cy1), (cx2, cy2), (cx1, cy2))
    return box, poly


def generate_benchmark_sample(
    sample_idx: int,
    *,
    seed: int = 1000,
    allow_rotation: bool = True,
) -> BenchmarkSample:
    """Render one synthetic benchmark screenshot with planted fake PII, QRs, and decoys."""
    rng = random.Random(seed + sample_idx)
    img_w, img_h = 920, 580
    dark_mode = (sample_idx % 2 == 1) if sample_idx > 0 else False
    bg = (22, 26, 34) if dark_mode else (246, 248, 252)
    card_bg = (34, 40, 50) if dark_mode else (255, 255, 255)
    fg = (232, 236, 244) if dark_mode else (22, 28, 38)
    muted = (150, 162, 178) if dark_mode else (95, 108, 124)
    border = (64, 76, 94) if dark_mode else (208, 216, 228)

    img = Image.new("RGB", (img_w, img_h), bg)
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle(
        (32, 32, img_w - 32, img_h - 32), radius=12, fill=card_bg, outline=border
    )

    font_hdr = ImageFont.load_default(size=18)
    font_body = ImageFont.load_default(size=22)

    person = rng.choice(_BENCH_PERSONS)
    street = rng.choice(_BENCH_STREETS)
    city = rng.choice(_BENCH_CITIES)
    org = rng.choice(_BENCH_ORGS)
    secret = rng.choice(_BENCH_SECRETS)
    email = f"{rng.choice(_BENCH_EMAIL_USERS)}@example.invalid"
    phone = rng.choice(_BENCH_PHONES)
    pan = rng.choice(_BENCH_PANS)
    aadhaar = _valid_verhoeff_aadhaar(rng)
    card = _valid_luhn_card(rng)

    template = ("kyc_card", "dev_creds", "bank_portal", "mobile_upi")[sample_idx % 4]
    spans: list[GroundTruthSpan] = []

    def add_pii(cat: DetectionType, txt: str, x: int, y: int) -> None:
        box, poly = _draw_text_span(draw, txt, x, y, font_body, fg, img_w, img_h)
        spans.append(GroundTruthSpan(category=cat, box=box, polygon=poly, is_decoy=False))

    def add_decoy(txt: str, x: int, y: int) -> None:
        _draw_text_span(draw, txt, x, y, font_hdr, muted, img_w, img_h)

    if template == "kyc_card":
        add_decoy("KYC Verification Portal - Order #904821120312", 64, 58)
        add_pii(DetectionType.PERSON, person, 64, 108)
        add_pii(DetectionType.ADDRESS, street, 64, 152)
        add_pii(DetectionType.ADDRESS, city, 64, 194)
        add_decoy("Employer:", 64, 242)
        add_pii(DetectionType.ORG, org, 178, 240)
        add_decoy("Aadhaar:", 64, 290)
        add_pii(DetectionType.AADHAAR, aadhaar, 178, 288)
        add_decoy("PAN:", 64, 338)
        add_pii(DetectionType.PAN, pan, 134, 336)
        add_decoy("Email:", 64, 386)
        add_pii(DetectionType.EMAIL, email, 146, 384)
        add_decoy("Change Password  |  Status: Verified", 64, 452)
    elif template == "dev_creds":
        add_decoy("Workspace Secrets - Timestamp 1700000123456", 64, 58)
        add_decoy("Owner:", 64, 112)
        add_pii(DetectionType.PERSON, person, 154, 110)
        add_decoy("Company:", 64, 162)
        add_pii(DetectionType.ORG, org, 184, 160)
        add_decoy("Password:", 64, 218)
        add_pii(DetectionType.PASSWORD, secret, 184, 216)
        add_decoy("API Key:", 64, 272)
        add_pii(DetectionType.API_KEY, f"sk_live_{secret[:4]}9A2xQ7mB", 172, 270)
        add_decoy("Phone:", 64, 326)
        add_pii(DetectionType.PHONE, phone, 154, 324)
        add_decoy("Docs: https://docs.local.test/v1/tokens/overview", 64, 444)
    elif template == "bank_portal":
        add_decoy("Card Settlement Statement - Ref 882716450192", 64, 58)
        add_pii(DetectionType.PERSON, person, 64, 112)
        add_decoy("Card No:", 64, 166)
        add_pii(DetectionType.CREDIT_CARD, card, 172, 164)
        add_decoy("PAN:", 64, 220)
        add_pii(DetectionType.PAN, pan, 134, 218)
        add_decoy("Billing:", 64, 274)
        add_pii(DetectionType.ADDRESS, city, 164, 272)
        add_decoy("Reset PIN  |  Download Receipt", 64, 444)
    else:
        add_decoy("Mobile Wallet Transfer - Session 774910283746", 64, 58)
        add_pii(DetectionType.PERSON, person, 64, 112)
        add_decoy("Aadhaar:", 64, 166)
        add_pii(DetectionType.AADHAAR, aadhaar, 178, 164)
        add_decoy("Email:", 64, 220)
        add_pii(DetectionType.EMAIL, email, 146, 218)
        add_decoy("PIN:", 64, 274)
        add_pii(DetectionType.PASSWORD, f"{rng.randint(1000, 9999)}", 122, 272)
        qr_patch = _make_qr_patch(f"upi://pay?pa=bench{sample_idx}@bank", dark_mode=dark_mode)
        qh, qw = qr_patch.shape[:2]
        qx, qy = 650, 140
        img.paste(Image.fromarray(qr_patch), (qx, qy))
        qr_box = BoundingBox(x=qx, y=qy, width=qw, height=qh)
        qr_poly: Polygon = ((qx, qy), (qx + qw, qy), (qx + qw, qy + qh), (qx, qy + qh))
        spans.append(GroundTruthSpan(category=DetectionType.QR_CODE, box=qr_box, polygon=qr_poly))
        add_decoy("Submit Transfer", 64, 444)

    angle_deg = 0.0
    if allow_rotation and sample_idx % 3 == 2:
        angle_deg = rng.choice([-7.0, 6.0, -5.0, 8.0])
        img = img.rotate(angle_deg, expand=False, fillcolor=bg)
        rotated_spans: list[GroundTruthSpan] = []
        for sp in spans:
            rot_poly = _rotate_polygon(sp.polygon, angle_deg, img_w, img_h)
            rot_box = BoundingBox.from_polygon(rot_poly, img_w, img_h)
            if rot_box is not None:
                rotated_spans.append(
                    GroundTruthSpan(
                        category=sp.category,
                        box=rot_box,
                        polygon=rot_poly,
                        is_decoy=sp.is_decoy,
                    )
                )
        spans = rotated_spans

    return BenchmarkSample(
        sample_id=f"bench_{sample_idx:04d}",
        template=template,
        theme="dark" if dark_mode else "light",
        angle_deg=angle_deg,
        image_rgb=np.asarray(img, dtype=np.uint8),
        ground_truth=tuple(spans),
    )


def generate_benchmark_suite(
    count: int = 8,
    *,
    seed: int = 1000,
    allow_rotation: bool = True,
) -> list[BenchmarkSample]:
    """Generate a deterministic list of synthetic benchmark screenshots."""
    return [
        generate_benchmark_sample(i, seed=seed, allow_rotation=allow_rotation) for i in range(count)
    ]


def _box_intersection(a: BoundingBox, b: BoundingBox) -> int:
    ix1 = max(a.x, b.x)
    iy1 = max(a.y, b.y)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0
    return (ix2 - ix1) * (iy2 - iy1)


def _box_iou(a: BoundingBox, b: BoundingBox) -> float:
    inter = _box_intersection(a, b)
    if inter <= 0:
        return 0.0
    union = a.area + b.area - inter
    return float(inter / union) if union > 0 else 0.0


def _categories_compatible(gt_cat: DetectionType, pred_cat: DetectionType) -> bool:
    if gt_cat == pred_cat:
        return True
    # LayoutLMv3 collapses SECRET -> PASSWORD; PIN/CVV/API_KEY share credential category equivalence
    return gt_cat in _CREDENTIAL_EQUIVALENTS and pred_cat in _CREDENTIAL_EQUIVALENTS


def _boxes_match(gt_box: BoundingBox, pred_box: BoundingBox) -> tuple[bool, float]:
    """Coverage-aware match rule handling word-vs-phrase box granularity (L-BM2)."""
    iou = _box_iou(gt_box, pred_box)
    if iou >= 0.35:
        return True, iou
    inter = _box_intersection(gt_box, pred_box)
    if inter <= 0:
        return False, 0.0
    min_area = min(gt_box.area, pred_box.area)
    overlap_ratio = inter / min_area if min_area > 0 else 0.0
    if overlap_ratio >= 0.70 and pred_box.area <= 4.0 * gt_box.area:
        return True, max(iou, overlap_ratio * 0.5)
    return False, 0.0


def _polygon_redaction_fraction(
    sanitized_rgb: NDArray[np.uint8], polygon: Polygon, black_threshold: int = 12
) -> float:
    """Measure fraction of pixels inside GT polygon wiped to near-black [0..12] (L-BM3)."""
    h, w = sanitized_rgb.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    pts = np.asarray(polygon, dtype=np.int32).reshape((-1, 1, 2))
    cv2.fillPoly(mask, [pts], 255)
    region_pixels = sanitized_rgb[mask == 255]
    if region_pixels.size == 0:
        return 0.0
    max_channel = np.max(region_pixels, axis=1)
    return float(np.mean(max_channel <= black_threshold))


def _compute_prf(tp: int, fp: int, fn: int) -> CategoryMetrics:
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return CategoryMetrics(
        tp=tp,
        fp=fp,
        fn=fn,
        precision=round(prec, 4),
        recall=round(rec, 4),
        f1=round(f1, 4),
    )


class PipelineRunner(Protocol):
    """Minimal protocol satisfied by RedactionPipeline and test doubles."""

    def redact(self, source: NDArray[np.uint8]) -> PipelineResult:
        ...


def evaluate_benchmark(
    pipeline: PipelineRunner,
    samples: Sequence[BenchmarkSample],
    *,
    mode_label: str,
    warmup: bool = True,
) -> BenchmarkReport:
    """Run pipeline over synthetic suite and compute F1, true pixel leaks, and latency."""
    if not samples:
        raise ValueError("samples must contain at least one BenchmarkSample")

    cold_start_ms = 0.0
    if warmup:
        t0 = time.perf_counter()
        pipeline.redact(samples[0].image_rgb)
        cold_start_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    cat_counts: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])  # tp, fp, fn
    verifier_passes = 0
    gt_total_pixels_spans = 0
    gt_redacted_spans = 0
    latencies: list[float] = []

    for sample in samples:
        t0 = time.perf_counter()
        result = pipeline.redact(sample.image_rgb)
        latencies.append((time.perf_counter() - t0) * 1000.0)

        if result.audit.zero_leak_passed:
            verifier_passes += 1

        # Greedy 1-to-1 matching by descending match score.
        active_gt = [sp for sp in sample.ground_truth if not sp.is_decoy]
        preds: list[Detection] = list(result.audit.detections)
        candidates: list[tuple[float, int, int]] = []
        for g_idx, gt in enumerate(active_gt):
            for p_idx, pred in enumerate(preds):
                if not _categories_compatible(gt.category, pred.category):
                    continue
                ok, score = _boxes_match(gt.box, pred.box)
                if ok:
                    candidates.append((score, g_idx, p_idx))
        candidates.sort(reverse=True)

        matched_gt: set[int] = set()
        matched_pred: set[int] = set()
        for _, g_idx, p_idx in candidates:
            if g_idx in matched_gt or p_idx in matched_pred:
                continue
            matched_gt.add(g_idx)
            matched_pred.add(p_idx)
            cat_counts[active_gt[g_idx].category.value][0] += 1

        for g_idx, gt in enumerate(active_gt):
            if g_idx not in matched_gt:
                cat_counts[gt.category.value][2] += 1
            gt_total_pixels_spans += 1
            if _polygon_redaction_fraction(result.sanitized_rgb, gt.polygon) >= 0.85:
                gt_redacted_spans += 1

        for p_idx, pred in enumerate(preds):
            if p_idx not in matched_pred:
                # In fast mode, PERSON/ADDRESS/ORG spans are intentionally unmodelled by LLM/NER;
                # still count any true FP honestly under predicted category.
                cat_counts[pred.category.value][1] += 1

    per_category = {
        cat: _compute_prf(tp, fp, fn)
        for cat, (tp, fp, fn) in sorted(cat_counts.items())
    }
    tot_tp = sum(v[0] for v in cat_counts.values())
    tot_fp = sum(v[1] for v in cat_counts.values())
    tot_fn = sum(v[2] for v in cat_counts.values())
    overall = _compute_prf(tot_tp, tot_fp, tot_fn)

    redaction_rate = gt_redacted_spans / gt_total_pixels_spans if gt_total_pixels_spans else 1.0
    lat_arr = np.asarray(latencies, dtype=np.float64)
    return BenchmarkReport(
        mode=mode_label,
        num_images=len(samples),
        overall=overall,
        per_category=per_category,
        verifier_pass_rate=round(verifier_passes / len(samples), 4),
        pixel_redaction_rate=round(redaction_rate, 4),
        true_pixel_leak_rate=round(1.0 - redaction_rate, 4),
        cold_start_ms=cold_start_ms,
        mean_ms=round(float(np.mean(lat_arr)), 2),
        p50_ms=round(float(np.percentile(lat_arr, 50)), 2),
        p95_ms=round(float(np.percentile(lat_arr, 95)), 2),
    )


def format_report(report: BenchmarkReport) -> str:
    """Format a BenchmarkReport as a concise human-readable terminal table."""
    lines = [
        f"=== Benchmark ({report.mode}, n={report.num_images}) ===",
        (
            f"Overall: P={report.overall.precision:.4f} R={report.overall.recall:.4f} "
            f"F1={report.overall.f1:.4f} (TP={report.overall.tp}, FP={report.overall.fp}, "
            f"FN={report.overall.fn})"
        ),
        (
            f"Safety : verifier_pass={report.verifier_pass_rate:.2%} | "
            f"pixel_redacted={report.pixel_redaction_rate:.2%} | "
            f"true_pixel_leak={report.true_pixel_leak_rate:.2%}"
        ),
        (
            f"Latency: cold_start={report.cold_start_ms:.1f}ms | mean={report.mean_ms:.1f}ms | "
            f"p50={report.p50_ms:.1f}ms | p95={report.p95_ms:.1f}ms"
        ),
        "Category           P       R      F1    TP   FP   FN",
    ]
    for cat, m in report.per_category.items():
        lines.append(
            f"{cat:<16} {m.precision:>6.4f} {m.recall:>6.4f} {m.f1:>6.4f} "
            f"{m.tp:>4d} {m.fp:>4d} {m.fn:>4d}"
        )
    return "\n".join(lines)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Benchmark local PII redaction pipeline.")
    parser.add_argument("--count", type=int, default=8, help="Synthetic screenshots to evaluate.")
    parser.add_argument("--seed", type=int, default=1000, help="Deterministic RNG seed.")
    parser.add_argument(
        "--mode",
        choices=("both", "fast", "full"),
        default="both",
        help="Compare fast vs full (if bundle available), or run a single mode.",
    )
    parser.add_argument("--model-dir", type=Path, default=Path("models/pii_ner_onnx"))
    parser.add_argument("--no-rotation", action="store_true", help="Disable skewed test scenes.")
    parser.add_argument("--out-json", type=Path, default=None, help="Optional JSON report output.")
    args = parser.parse_args()

    samples = generate_benchmark_suite(
        count=args.count, seed=args.seed, allow_rotation=not args.no_rotation
    )
    modes_to_run: list[PipelineMode] = []
    if args.mode in ("both", "fast"):
        modes_to_run.append(PipelineMode.FAST)
    if args.mode in ("both", "full"):
        if LayoutLMv3Detector(model_dir=args.model_dir).is_available():
            modes_to_run.append(PipelineMode.FULL)
        elif args.mode == "full":
            raise SystemExit(f"Missing ONNX bundle at '{args.model_dir}' for --mode full.")

    reports: list[BenchmarkReport] = []
    for mode in modes_to_run:
        pipeline = RedactionPipeline(mode=mode, model_dir=args.model_dir)
        rep = evaluate_benchmark(pipeline, samples, mode_label=mode.value)
        reports.append(rep)
        print(format_report(rep))
        print()

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {"reports": [r.to_dict() for r in reports]}
        args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved benchmark JSON to {args.out_json}")


if __name__ == "__main__":
    main()
