# ROADMAP — on-device-pii-redactor

> **What this is:** Scoped, atomic tasks. Each task is small enough for ONE prompt and has a clear "done" test. The AI does one at a time.
> **Rule:** If a task touches more than ~3 files or has "and" in the title, split it.

## Task template
```
- [ ] T-000 Title
  - Goal:
  - Files likely touched:
  - Done when:
```

## Now
- Presentation documentation (`docs/MODEL_TRAINING_REPORT.md`, `docs/TECHNOLOGY_STACK.md`, `README.md`)

## Next
- Final repo cleanup, audit log (`DIFFS.md`), and handoff

## Later / ideas
- [ ] T-013 Optional local FastAPI HTTP sidecar for AI browser agents (requires `fastapi` + `uvicorn` approval in `DEPENDENCIES.md`).

## Done
- [x] T-001 Define project purpose, constraints, architecture, and data flow
- [x] T-002 Select tech stack, approve dependencies, and initialize Python 3.12 skeleton (`uv`)
- [x] T-003 Core data models & image preprocessor (`models.py`, `prep.py`, `test_prep.py`)
- [x] T-004 Pluggable `OCRBackend` (`RapidOCRBackend`, `TesseractBackend`) & `line_builder.py` (`test_line_builder.py`)
- [x] T-004b Rotated-polygon preservation & virtual-upright coordinate deskewing (`models.py`, `prep.py`, `ocr/*`, 19/19 tests)
- [x] T-005 Deterministic rules, checksums & OCR typo tolerance (`detectors/checksums.py`, `detectors/patterns.py`, `test_detectors_rules.py`, 25/25 tests)
- [x] T-006 Spatial Label-Neighbor secret detector (`detectors/label_neighbor.py`, `detectors/base.py`, `test_label_neighbor.py`, 29/29 tests)
- [x] T-007a Colab `LayoutLMv3` fine-tuning & hybrid HF/Indian UI corpus (`training/*`, `test_training_corpus.py`, 33/33 tests)
- [x] T-007b Local multimodal `LayoutLMv3` ONNX & Presidio baseline (`detectors/multimodal.py`, `detectors/ner.py`, `test_multimodal.py`, 37/37 tests)
- [x] T-008 Local MediaPipe BlazeFace & QR code detector (`detectors/faces.py`, `detectors/qr.py`, `test_faces_qr.py`, 41/41 tests)
- [x] T-009 Pixel masking & Zero-Leak Verification pass (`masking.py`, `verifier.py`, `test_masking_verifier.py`, 44/44 tests)
- [x] T-010 End-to-end pipeline & `pii-redact` CLI (`pipeline.py`, `cli.py`, `test_pipeline_e2e.py`, 48/48 tests)
- [x] T-011 Synthetic benchmark generator & evaluator (`benchmark.py`, `test_benchmark.py`, 51/51 tests)
- [x] T-012 Streamlit Interactive Showcase UI (`ui_helpers.py`, `ui_app.py`, `.streamlit/config.toml`, `test_ui_helpers.py`, 55/55 tests)
