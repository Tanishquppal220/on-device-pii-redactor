"""Streamlit showcase UI for the updated YOLO26 + Fast Privacy Redaction Pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import streamlit as st

from pii_redactor.detectors.faces import AdaptiveFaceDetector
from pii_redactor.detectors.multimodal import ModelNotFoundError
from pii_redactor.detectors.vision_fields import VisionModelNotFoundError, YOLO26IDDetector
from pii_redactor.masking import RedactionStyle
from pii_redactor.pipeline import PipelineMode, RedactionPipeline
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

_DEFAULT_VISION_DIR = Path("models/id_field_yolo26")
_DEFAULT_NER_DIR = Path("models/pii_ner_onnx")
_DEFAULT_BLAZEFACE = Path("models/blaze_face_short_range.tflite")

_YOLO_METRICS_PATH = Path("docs/artifacts/yolo26/metrics.json")
_YOLO_MAP_PNG = Path("docs/artifacts/yolo26/baseline_vs_finetuned_map.png")
_YOLO_CURVES_PNG = Path("docs/artifacts/yolo26/training_curves.png")
_YOLO_PR_PNG = Path("docs/artifacts/yolo26/BoxPR_curve.png")
_YOLO_CM_PNG = Path("docs/artifacts/yolo26/confusion_matrix_normalized.png")


@st.cache_resource(show_spinner="Loading local YOLO26 ONNX & OCR privacy models...")
def _get_cached_pipeline(
    mode_value: str,
    vision_dir_str: str,
    ner_dir_str: str,
    style_value: str,
    strict_verify: bool,
) -> RedactionPipeline:
    """Instantiate once per config tuple to avoid reloads on Streamlit reruns (L-UI1)."""
    return RedactionPipeline(
        mode=PipelineMode(mode_value),
        model_dir=Path(ner_dir_str),
        vision_model_dir=Path(vision_dir_str),
        blazeface_model_path=_DEFAULT_BLAZEFACE,
        style=RedactionStyle(style_value),
        strict_verify=strict_verify,
    )


@st.cache_data
def _get_demo_presets() -> dict[str, tuple[str, Any]]:
    return load_demo_presets()


def _render_sidebar(yolo_available: bool) -> tuple[str, str, bool, bool, str]:
    with st.sidebar:
        st.header("Privacy Gate Controls")
        st.success("100% Offline • Zero Cloud Calls • Zero Secret Logging")

        selected_mode = st.radio(
            "Pipeline Mode",
            options=["auto", "fast", "full"],
            format_func=lambda m: {
                "auto": "auto (Recommended: YOLO26 IDs + Rules + .env Slicing + QR)",
                "fast": "fast (OCR Rules + .env Slicing + QR/Faces only)",
                "full": "full (All Local Models incl. Multimodal Transformer)",
            }[m],
        )
        selected_style = st.radio(
            "Replacement Style",
            options=list(REDACTION_STYLE_OPTIONS.keys()),
            format_func=lambda s: REDACTION_STYLE_OPTIONS[s],
        )
        strict_verify = st.radio(
            "Zero-Leak Verification",
            options=list(VERIFY_MODE_OPTIONS.keys()),
            format_func=lambda v: VERIFY_MODE_OPTIONS[v],
        )
        show_overlay = st.checkbox("Annotate Detection Layers on Output", value=True)
        st.divider()

        st.subheader("Active Local Models")
        if yolo_available:
            onnx_mb = (_DEFAULT_VISION_DIR / "model.onnx").stat().st_size / (1024 * 1024)
            st.write(f"- **YOLO26n ID Field ONNX:** Ready (`{onnx_mb:.2f} MB`, NMS-free)")
        else:
            st.warning("- **YOLO26n ID Field ONNX:** Missing `models/id_field_yolo26/`")

        face_detector = AdaptiveFaceDetector(_DEFAULT_BLAZEFACE)
        st.write("- **OCR + Rules:** `RapidOCR` + Verhoeff/Luhn/`.env` slicing")
        st.write(f"- **Face / QR:** `{face_detector.name}` + `opencv_qr`")
        st.write("- **Telemetry:** Disabled (`gatherUsageStats = false`)")

        input_source = st.radio(
            "Image Input Source",
            options=["Synthetic Demo Preset", "Upload Screenshot"],
        )

    return selected_mode, selected_style, strict_verify, show_overlay, input_source


def _render_live_tab(
    selected_mode: str,
    selected_style: str,
    strict_verify: bool,
    show_overlay: bool,
    input_source: str,
) -> None:
    target_rgb = None
    source_name = "demo_sample"

    st.info(GOV_ID_PRESET_NOTICE)

    if input_source == "Synthetic Demo Preset":
        presets = _get_demo_presets()
        preset_key = st.selectbox(
            "Select Synthetic Demo Scenario",
            options=list(presets.keys()),
            format_func=lambda k: presets[k][0],
        )
        label, target_rgb = presets[preset_key]
        source_name = preset_key
        st.caption(f"Loaded synthetic scenario (`{label}`) — zero real PII used.")
    else:
        uploaded = st.file_uploader(
            "Upload ID Photo or Screenshot (PNG, JPG, WebP, TIFF — decoded purely in memory)",
            type=["png", "jpg", "jpeg", "webp", "tif", "tiff"],
        )
        if uploaded is not None:
            source_name = Path(uploaded.name).stem
            try:
                target_rgb = decode_image_bytes(uploaded.getvalue())
            except ValueError as exc:
                st.error(str(exc))
                return

    if target_rgb is None:
        st.info("Upload an image in the sidebar or select a synthetic demo preset to begin.")
        return

    try:
        pipeline = _get_cached_pipeline(
            selected_mode,
            str(_DEFAULT_VISION_DIR),
            str(_DEFAULT_NER_DIR),
            selected_style,
            strict_verify,
        )
        result = pipeline.redact(target_rgb)
    except (ModelNotFoundError, VisionModelNotFoundError, ValueError, OSError) as exc:
        st.error(f"Redaction failed cleanly without leaking data: {exc}")
        return

    audit = result.audit
    total_detected = sum(audit.counts.values())
    ver_label = (
        "PASSED (0 leaks)" if audit.zero_leak_passed else f"FAILED ({audit.residual_leaks_count})"
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Masked Entities", total_detected)
    m2.metric("Zero-Leak Check", ver_label)
    m3.metric("Residual Leaks", audit.residual_leaks_count)
    m4.metric("Total Latency", f"{audit.timings_ms.total:.0f} ms")

    display_after = (
        render_detection_overlay(result.sanitized_rgb, audit)
        if show_overlay
        else result.sanitized_rgb
    )

    col_before, col_after = st.columns(2)
    with col_before:
        st.subheader("Original Image (Before Gate)")
        st.image(target_rgb, width="stretch")
    with col_after:
        st.subheader("Sanitized Output (Safe to Share)")
        st.image(display_after, width="stretch")

    dl_col1, dl_col2 = st.columns(2)
    with dl_col1:
        st.download_button(
            label="Download Clean Sanitized PNG",
            data=encode_png_bytes(result.sanitized_rgb),
            file_name=f"{source_name}_redacted.png",
            mime="image/png",
        )
    with dl_col2:
        st.download_button(
            label="Download Secret-Free Audit JSON",
            data=audit.model_dump_json(indent=2),
            file_name=f"{source_name}_audit.json",
            mime="application/json",
        )

    st.divider()
    detail_col1, detail_col2 = st.columns([3, 2])
    with detail_col1:
        st.subheader("Layer Detections (Zero Secrets Logged)")
        rows = build_detection_rows(audit)
        if rows:
            st.dataframe(rows, width="stretch", hide_index=True)
        else:
            st.write("No sensitive entities detected.")
    with detail_col2:
        st.subheader("Pipeline Stage Timings (ms)")
        st.bar_chart(build_stage_timing_rows(audit))

    with st.expander("Inspect Secret-Free RedactionAuditLog JSON"):
        st.json(audit.model_dump(mode="json"))


def _render_metrics_tab() -> None:
    yolo_metrics = load_json_if_exists(_YOLO_METRICS_PATH)

    st.subheader("YOLO26n Government ID & Visual PII Model (Colab Tesla T4)")
    if yolo_metrics is not None:
        base_map = yolo_metrics["baseline_holdout"]["map50"]
        ft = yolo_metrics["finetuned_holdout"]
        onnx = yolo_metrics["onnx_verification"]
        splits = yolo_metrics["dataset_counts"]["splits"]

        st.caption(
            f"Fine-tuned `{yolo_metrics['base_model']}` across "
            f"`{splits['train']}` train / `{splits['valid']}` val / `{splits['test']}` "
            f"unseen holdout images (`pii-detection`, `adhaar-pan`, `pan-1.8k`, `midv500`)."
        )

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Zero-Shot mAP@50", f"{base_map:.4f}")
        c2.metric(
            "YOLO26n Holdout mAP@50",
            f"{ft['map50']:.4f}",
            delta=f"+{ft['map50'] - base_map:.4f}",
        )
        c3.metric("CPU ONNX Speed", f"{onnx['cpu_onnx_ms_per_image']:.1f} ms/img")
        c4.metric("ONNX Bundle Size", f"{onnx['model_size_mb']:.2f} MB")

        class_rows = build_yolo_class_rows(yolo_metrics)
        if class_rows:
            st.subheader("Per-Field Holdout Performance (746 Unseen Images)")
            st.dataframe(class_rows, width="stretch", hide_index=True)
    else:
        st.info("Place `docs/artifacts/yolo26/metrics.json` to display YOLO26n metrics.")

    st.divider()
    r1_col1, r1_col2 = st.columns(2)
    if _YOLO_MAP_PNG.is_file():
        with r1_col1:
            st.image(
                str(_YOLO_MAP_PNG),
                caption="Zero-Shot vs. Fine-Tuned YOLO26n mAP@50",
                width="stretch",
            )
    if _YOLO_CURVES_PNG.is_file():
        with r1_col2:
            st.image(
                str(_YOLO_CURVES_PNG),
                caption="YOLO26n Training Loss & mAP Progression (35 Epochs)",
                width="stretch",
            )

    r2_col1, r2_col2 = st.columns(2)
    if _YOLO_PR_PNG.is_file():
        with r2_col1:
            st.image(str(_YOLO_PR_PNG), caption="Precision-Recall Curve (BoxPR)", width="stretch")
    if _YOLO_CM_PNG.is_file():
        with r2_col2:
            st.image(str(_YOLO_CM_PNG), caption="Normalized Confusion Matrix", width="stretch")


def main() -> None:
    st.set_page_config(
        page_title="On-Device Visual PII & Credential Redactor",
        page_icon="🛡️",
        layout="wide",
    )
    st.title("On-Device Visual PII & Credential Redactor")
    st.caption(
        "Local privacy gate: Image Prep & RapidOCR -> Deterministic Rules & Label-Preserving .env "
        "Slicing -> Fine-Tuned YOLO26n ID Field ONNX -> Multi-QR & Faces ->"
        " Fast Cropped Verification."
    )

    yolo_available = YOLO26IDDetector(model_dir=_DEFAULT_VISION_DIR).is_available()
    selected_mode, selected_style, strict_verify, show_overlay, input_source = _render_sidebar(
        yolo_available
    )

    tab_live, tab_metrics = st.tabs(["Live Privacy Filter", "YOLO26 Model & Proof"])
    with tab_live:
        _render_live_tab(selected_mode, selected_style, strict_verify, show_overlay, input_source)
    with tab_metrics:
        _render_metrics_tab()


if __name__ == "__main__":
    main()
