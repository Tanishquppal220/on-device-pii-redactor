# MODELS — on-device-pii-redactor

> **What this is:** Which AI model built which subsystem. Useful when a bug appears: you know whose habits to suspect, and which model to hand the fix to.

**Default model:** Gemini 4 Hydrogen

| Date | Subsystem / task | Model | Quality (1-5) | Notes (strengths, quirks, mistakes) |
|---|---|---|---|---|
| 2026-12-06 | Project scaffold (`T-001`, `T-002`) | Gemini 4 Hydrogen | | Initialized `ai/` spec, Python 3.12 `uv` env, smoke test |
| 2026-12-06 | Core models & image prep (`T-003`) | Gemini 4 Hydrogen | | Implemented `models.py`, `prep.py`, `test_prep.py` (8 passed, strict `mypy` & `ruff` clean) |
| 2026-12-06 | Pluggable OCR & line builder (`T-004`) | Gemini 4 Hydrogen | | Implemented `ocr/*` (`RapidOCRBackend`, `TesseractBackend`, `line_builder.py`), 15/15 passed |
| 2026-12-06 | Rotated polygon & deskew (`T-004b`) | Gemini 4 Hydrogen | | Added oriented polygons, `text_cls` 180-deg fix, virtual-upright `line_builder` (19/19 passed) |
| 2026-12-06 | Deterministic rules & checksums (`T-005`) | Gemini 4 Hydrogen | | Implemented `checksums.py`, `patterns.py`, `test_detectors_rules.py` (`25/25` passed) |
| 2026-12-06 | Spatial Label-Neighbor (`T-006`) | Gemini 4 Hydrogen | | Implemented `label_neighbor.py`, `detectors/base.py`, `test_label_neighbor.py` (`29/29` passed) |
| 2026-12-06 | Colab `LayoutLMv3` corpus & script (`T-007a`) | Gemini 4 Hydrogen | | Built `training/*` (disjoint synthetic + HF adapters + ONNX INT8 export), `33/33` passed |
| 2026-12-06 | Multimodal `LayoutLMv3` & Presidio (`T-007b`) | Gemini 4 Hydrogen | | Implemented `multimodal.py`, `ner.py`, `test_multimodal.py` (`37/37` passed) |
| 2026-12-06 | BlazeFace & Multi-QR (`T-008`) | Gemini 4 Hydrogen | | Implemented `faces.py`, `qr.py`, `test_faces_qr.py` (`41/41` passed) |
| 2026-12-07 | Pixel masking & Zero-Leak (`T-009`) | Gemini 4 Hydrogen | | Implemented `masking.py`, `verifier.py`, `test_masking_verifier.py` (`44/44` passed) |
| 2026-12-07 | Pipeline & `pii-redact` CLI (`T-010`) | Gemini 4 Hydrogen | | Implemented `pipeline.py`, `cli.py`, `test_pipeline_e2e.py` (`48/48` passed) |

## Model quirks learned
-
