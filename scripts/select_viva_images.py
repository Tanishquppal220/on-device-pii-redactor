"""Batch-evaluate validation images and keep only the top diverse viva showcase samples.

Runs RedactionPipeline across all images in a folder using bounded multiprocessing,
ranks candidates using a secret-free multi-layer quality + diversity rubric, saves a
3-panel visual preview for top candidates, writes a secret-free JSON report, and
optionally archives unselected images so only the Top-K remain in the validation folder.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import shutil
import sys
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pii_redactor.models import RedactionAuditLog
    from pii_redactor.pipeline import RedactionPipeline

_IMAGE_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"})
_DETERMINISTIC_METHODS: frozenset[str] = frozenset(
    {
        "verhoeff",
        "luhn",
        "pan_regex",
        "email_regex",
        "phone_regex",
        "api_key_prefix",
        "high_entropy",
    }
)
_VISUAL_BIOMETRIC_CATEGORIES: frozenset[str] = frozenset(
    {"FACE", "QR_CODE", "SIGNATURE"}
)

_WORKER_PIPELINE: Any = None


@dataclass(frozen=True, slots=True)
class VivaCandidate:
    """Secret-free evaluation record for one validation image."""

    filename: str
    source_group: str
    image_width: int
    image_height: int
    zero_leak_passed: bool
    residual_leaks_count: int
    detection_count: int
    unique_categories: int
    unique_methods: int
    counts: dict[str, int]
    methods: tuple[str, ...]
    mean_confidence: float
    total_ms: float
    eligible: bool
    score: float
    error: str | None = None


def infer_source_group(filename: str) -> str:
    """Group validation filenames by dataset origin prefix."""
    lower = filename.lower()
    for prefix in ("adhaar_pan", "midv500", "pii_detection", "pan"):
        if lower.startswith(f"{prefix}_") or lower == prefix:
            return prefix
    return "other"


def score_viva_candidate(audit: RedactionAuditLog) -> tuple[bool, float]:
    """Compute (eligible, viva_score) purely from secret-free audit metadata."""
    n_det = len(audit.detections)
    if not audit.zero_leak_passed or audit.residual_leaks_count > 0 or n_det < 3:
        return (False, 0.0)

    categories = {d.category.value for d in audit.detections}
    methods = {d.method for d in audit.detections}
    mean_conf = sum(d.confidence for d in audit.detections) / n_det

    score = 0.0
    score += len(categories) * 18.0
    score += len(methods) * 15.0
    if "yolo26_id_onnx" in methods:
        score += 12.0
    if methods & _DETERMINISTIC_METHODS:
        score += 10.0
    if categories & _VISUAL_BIOMETRIC_CATEGORIES:
        score += 10.0
    if "layoutlmv3_onnx" in methods:
        score += 8.0
    if "label_neighbor" in methods or "label_neighbor_inline" in methods:
        score += 6.0

    # Reward crisp 3-10 box layouts; gently penalize overly cluttered 15+ box screens.
    score += min(n_det, 10) * 2.5 - max(0, n_det - 12) * 3.0
    score += mean_conf * 20.0
    score += max(0.0, 10.0 - (audit.timings_ms.total / 1500.0))
    return (True, round(score, 3))


def select_diverse_top_k(
    candidates: Sequence[VivaCandidate],
    top_k: int = 6,
) -> list[VivaCandidate]:
    """Pick top-K eligible candidates balancing dataset source and category diversity."""
    if top_k <= 0:
        return []

    eligible = sorted(
        (c for c in candidates if c.eligible),
        key=lambda c: (-c.score, c.total_ms, c.filename),
    )
    if len(eligible) < top_k:
        # Fallback only among zero-leak-passing images if fewer than top_k had >=3 boxes.
        seen_names = {c.filename for c in eligible}
        fallback = sorted(
            (
                c
                for c in candidates
                if c.zero_leak_passed
                and c.residual_leaks_count == 0
                and c.filename not in seen_names
            ),
            key=lambda c: (-c.detection_count, -c.mean_confidence, c.total_ms, c.filename),
        )
        eligible.extend(fallback[: max(0, top_k - len(eligible))])

    selected: list[VivaCandidate] = []
    chosen_names: set[str] = set()
    seen_signatures: set[tuple[str, frozenset[str]]] = set()

    # Pass 1: Take the single best candidate from each dataset source group first.
    by_group: dict[str, list[VivaCandidate]] = {}
    for cand in eligible:
        by_group.setdefault(cand.source_group, []).append(cand)

    group_leaders = sorted(
        (items[0] for items in by_group.values()),
        key=lambda c: (-c.score, c.total_ms, c.filename),
    )
    for leader in group_leaders:
        if len(selected) >= top_k:
            break
        selected.append(leader)
        chosen_names.add(leader.filename)
        seen_signatures.add((leader.source_group, frozenset(leader.counts.keys())))

    # Pass 2: Prefer candidates with unseen (source_group, category_set) signatures.
    for cand in eligible:
        if len(selected) >= top_k:
            break
        if cand.filename in chosen_names:
            continue
        sig = (cand.source_group, frozenset(cand.counts.keys()))
        if sig not in seen_signatures:
            selected.append(cand)
            chosen_names.add(cand.filename)
            seen_signatures.add(sig)

    # Pass 3: Fill any remaining slots strictly by highest score.
    for cand in eligible:
        if len(selected) >= top_k:
            break
        if cand.filename not in chosen_names:
            selected.append(cand)
            chosen_names.add(cand.filename)

    return selected


def _init_worker(
    mode: str,
    style: str,
    threads_per_worker: int,
    model_dir: str,
    vision_model_dir: str,
) -> None:
    """Initialize thread caps before importing CV/ONNX libs inside a spawned worker."""
    global _WORKER_PIPELINE
    t_str = str(max(1, threads_per_worker))
    os.environ["OPENCV_OPENCL_DEVICE"] = "disabled"
    os.environ["OMP_NUM_THREADS"] = t_str
    os.environ["OPENBLAS_NUM_THREADS"] = t_str
    os.environ["MKL_NUM_THREADS"] = t_str
    os.environ["ORT_NUM_THREADS"] = t_str

    import cv2
    import onnxruntime as ort  # type: ignore[import-untyped]

    cv2.setNumThreads(max(1, threads_per_worker))
    _orig_session = ort.InferenceSession

    class _BoundedInferenceSession(_orig_session):  # type: ignore[misc, valid-type]
        def __init__(self, path_or_bytes: Any, sess_options: Any = None, **kwargs: Any) -> None:
            if sess_options is None:
                sess_options = ort.SessionOptions()
            sess_options.intra_op_num_threads = max(1, threads_per_worker)
            sess_options.inter_op_num_threads = 1
            super().__init__(path_or_bytes, sess_options=sess_options, **kwargs)

    ort.InferenceSession = _BoundedInferenceSession

    from pii_redactor.masking import RedactionStyle
    from pii_redactor.pipeline import PipelineMode, RedactionPipeline

    _WORKER_PIPELINE = RedactionPipeline(
        mode=PipelineMode(mode),
        style=RedactionStyle(style),
        strict_verify=False,
        model_dir=Path(model_dir),
        vision_model_dir=Path(vision_model_dir),
    )


def _evaluate_one(image_path_str: str) -> VivaCandidate:
    """Evaluate one image inside a worker process and return secret-free metrics."""
    path = Path(image_path_str)
    group = infer_source_group(path.name)
    if _WORKER_PIPELINE is None:
        raise RuntimeError("Worker pipeline was not initialized.")

    try:
        result = _WORKER_PIPELINE.redact(path)
        audit = result.audit
        eligible, score = score_viva_candidate(audit)
        methods = tuple(sorted({d.method for d in audit.detections}))
        categories = {d.category.value for d in audit.detections}
        mean_conf = (
            sum(d.confidence for d in audit.detections) / len(audit.detections)
            if audit.detections
            else 0.0
        )
        return VivaCandidate(
            filename=path.name,
            source_group=group,
            image_width=audit.image_width,
            image_height=audit.image_height,
            zero_leak_passed=audit.zero_leak_passed,
            residual_leaks_count=audit.residual_leaks_count,
            detection_count=len(audit.detections),
            unique_categories=len(categories),
            unique_methods=len(methods),
            counts={k.value: v for k, v in sorted(audit.counts.items())},
            methods=methods,
            mean_confidence=round(mean_conf, 4),
            total_ms=audit.timings_ms.total,
            eligible=eligible,
            score=score,
        )
    except Exception as exc:  # noqa: BLE001 — keep batch scan resilient per image
        return VivaCandidate(
            filename=path.name,
            source_group=group,
            image_width=0,
            image_height=0,
            zero_leak_passed=False,
            residual_leaks_count=0,
            detection_count=0,
            unique_categories=0,
            unique_methods=0,
            counts={},
            methods=(),
            mean_confidence=0.0,
            total_ms=0.0,
            eligible=False,
            score=0.0,
            error=type(exc).__name__,
        )


def _build_three_panel_preview(
    image_path: Path,
    pipeline: RedactionPipeline,
    out_path: Path,
) -> dict[str, object]:
    """Render Original | Color-Coded Overlay | Sanitized Placeholder side-by-side PNG."""
    import cv2
    import numpy as np
    from PIL import Image

    from pii_redactor.pipeline import save_rgb_image
    from pii_redactor.prep import load_and_prepare
    from pii_redactor.ui_helpers import render_detection_overlay

    prepared = load_and_prepare(image_path, upscale_min_width=0, upscale_min_dim=0)
    result = pipeline.redact(image_path)
    overlay = render_detection_overlay(prepared.original_rgb, result.audit)
    sanitized = result.sanitized_rgb

    h, w = prepared.original_rgb.shape[:2]
    if overlay.shape[:2] != (h, w):
        overlay = np.asarray(
            cv2.resize(overlay, (w, h), interpolation=cv2.INTER_AREA), dtype=np.uint8
        )
    if sanitized.shape[:2] != (h, w):
        sanitized = np.asarray(
            cv2.resize(sanitized, (w, h), interpolation=cv2.INTER_AREA), dtype=np.uint8
        )

    gap = 12
    header_h = 34
    canvas = np.full((h + header_h, w * 3 + gap * 2, 3), 246, dtype=np.uint8)
    canvas[header_h : header_h + h, 0:w] = prepared.original_rgb
    canvas[header_h : header_h + h, w + gap : w * 2 + gap] = overlay
    canvas[header_h : header_h + h, w * 2 + gap * 2 : w * 3 + gap * 2] = sanitized

    titles = [
        ("1. Original Input", 8),
        (f"2. Detected Layers ({len(result.audit.detections)} boxes)", w + gap + 8),
        (
            f"3. Sanitized (<TAG>) | Zero-Leak: {result.audit.zero_leak_passed}",
            w * 2 + gap * 2 + 8,
        ),
    ]
    for label, tx in titles:
        cv2.putText(
            canvas,
            label,
            (tx, 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (25, 32, 44),
            2,
            lineType=cv2.LINE_AA,
        )

    save_rgb_image(canvas, out_path)
    # Also save clean sanitized-only PNG for presentation embedding if desired.
    sanitized_only = out_path.with_name(f"{out_path.stem}_sanitized.png")
    save_rgb_image(sanitized, sanitized_only)
    overlay_only = out_path.with_name(f"{out_path.stem}_overlay.png")
    save_rgb_image(overlay, overlay_only)
    Image.fromarray(prepared.original_rgb, mode="RGB").save(
        out_path.with_name(f"{out_path.stem}_before.png"), format="PNG"
    )
    return result.audit.model_dump(mode="json")


def archive_unselected_images(
    images_dir: Path,
    keep_filenames: set[str],
    archive_dir: Path,
) -> int:
    """Move every image in images_dir not in keep_filenames into archive_dir."""
    archive_dir.mkdir(parents=True, exist_ok=True)
    moved = 0
    for item in sorted(images_dir.iterdir()):
        if not item.is_file() or item.suffix.lower() not in _IMAGE_EXTENSIONS:
            continue
        if item.name in keep_filenames:
            continue
        dest = archive_dir / item.name
        shutil.move(str(item), str(dest))
        moved += 1
    return moved


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for batch viva validation selection."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=Path("training/yolo/images"),
        help="Folder containing validation images to score.",
    )
    parser.add_argument(
        "--archive-dir",
        type=Path,
        default=Path("training/yolo/images_archive"),
        help="Backup folder where unselected images are moved when --apply is set.",
    )
    parser.add_argument(
        "--preview-dir",
        type=Path,
        default=Path("training/yolo/viva_preview"),
        help="Output folder for 3-panel before/overlay/after preview PNGs.",
    )
    parser.add_argument(
        "--report-json",
        type=Path,
        default=Path("training/yolo/viva_selection_report.json"),
        help="Path for the secret-free selection report JSON.",
    )
    parser.add_argument("--top-k", type=int, default=6, help="Number of top images to keep.")
    parser.add_argument(
        "--mode",
        type=str,
        default="auto",
        choices=["auto", "fast", "full"],
        help="RedactionPipeline mode.",
    )
    parser.add_argument(
        "--style",
        type=str,
        default="placeholder",
        choices=["placeholder", "black"],
        help="Masking style for previews.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Parallel worker processes (bounded to avoid ONNX RAM spikes).",
    )
    parser.add_argument(
        "--threads-per-worker",
        type=int,
        default=1,
        help="OMP/ORT threads per worker process.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional cap on number of images to inspect (0 = all).",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Move non-top-K images to --archive-dir so --images-dir keeps only Top-K.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Run batch evaluation, generate previews/report, and optionally prune folder."""
    args = parse_args(argv)
    images_dir: Path = args.images_dir
    if not images_dir.is_dir():
        print(f"Error: images directory not found: {images_dir}", file=sys.stderr)
        return 2

    image_paths = sorted(
        p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_EXTENSIONS
    )
    if args.limit > 0:
        image_paths = image_paths[: args.limit]
    if not image_paths:
        print(f"Error: no images found in {images_dir}", file=sys.stderr)
        return 2

    total = len(image_paths)
    print(
        f"Scanning {total} validation images in {images_dir} "
        f"(mode={args.mode}, workers={args.workers})..."
    )

    os.environ.setdefault("OPENCV_OPENCL_DEVICE", "disabled")
    candidates: list[VivaCandidate] = []
    mp_ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=max(1, args.workers),
        mp_context=mp_ctx,
        initializer=_init_worker,
        initargs=(
            args.mode,
            args.style,
            args.threads_per_worker,
            "models/pii_ner_onnx",
            "models/id_field_yolo26",
        ),
    ) as executor:
        futures = {executor.submit(_evaluate_one, str(p)): p for p in image_paths}
        for idx, fut in enumerate(as_completed(futures), start=1):
            cand = fut.result()
            candidates.append(cand)
            if idx % 25 == 0 or idx == total:
                eligible_so_far = sum(1 for c in candidates if c.eligible)
                print(
                    f"  [{idx}/{total}] processed (eligible={eligible_so_far}, "
                    f"last={cand.filename}, score={cand.score:.1f})",
                    flush=True,
                )

    candidates.sort(key=lambda c: (-c.score, c.total_ms, c.filename))
    top_selected = select_diverse_top_k(candidates, top_k=args.top_k)

    from pii_redactor.masking import RedactionStyle
    from pii_redactor.pipeline import PipelineMode, RedactionPipeline

    args.preview_dir.mkdir(parents=True, exist_ok=True)
    preview_pipeline = RedactionPipeline(
        mode=PipelineMode(args.mode),
        style=RedactionStyle(args.style),
        strict_verify=False,
    )
    top_previews: list[dict[str, object]] = []
    for rank, cand in enumerate(top_selected, start=1):
        src_img = images_dir / cand.filename
        preview_file = args.preview_dir / f"top{rank}_{Path(cand.filename).stem}.png"
        audit_dict = _build_three_panel_preview(src_img, preview_pipeline, preview_file)
        top_previews.append(
            {
                "rank": rank,
                **asdict(cand),
                "preview_file": str(preview_file),
                "audit": audit_dict,
            }
        )

    # Also render a few diverse runner-up previews for manual spot-checking.
    chosen_names = {c.filename for c in top_selected}
    extra_candidates = [c for c in candidates if c.eligible and c.filename not in chosen_names][:6]
    for extra_idx, cand in enumerate(extra_candidates, start=1):
        src_img = images_dir / cand.filename
        preview_file = args.preview_dir / f"alt{extra_idx}_{Path(cand.filename).stem}.png"
        _build_three_panel_preview(src_img, preview_pipeline, preview_file)

    archived_count = 0
    if args.apply:
        keep_names = {c.filename for c in top_selected}
        archived_count = archive_unselected_images(images_dir, keep_names, args.archive_dir)

    report = {
        "total_evaluated": total,
        "eligible_count": sum(1 for c in candidates if c.eligible),
        "zero_leak_pass_count": sum(1 for c in candidates if c.zero_leak_passed),
        "error_count": sum(1 for c in candidates if c.error is not None),
        "archived_count": archived_count,
        "images_dir": str(images_dir),
        "archive_dir": str(args.archive_dir) if args.apply else None,
        "top_k": top_previews,
        "runner_ups": [asdict(c) for c in candidates[:20]],
    }
    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    args.report_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\nTop selected viva validation images:")
    for rank, cand in enumerate(top_selected, start=1):
        print(
            f"  #{rank} {cand.filename} ({cand.source_group}) | "
            f"score={cand.score} | dets={cand.detection_count} | "
            f"cats={list(cand.counts.keys())} | {cand.total_ms} ms"
        )
    if args.apply:
        print(f"\nMoved {archived_count} unselected images to {args.archive_dir}.")
        print(f"Remaining images in {images_dir}: {len(top_selected)}")
    print(f"Saved report to {args.report_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
