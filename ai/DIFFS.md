# DIFFS — on-device-pii-redactor

> **What this is:** Audit trail of approved AI changes mapped to commit hashes, so I can always trace what changed, why, and by which model.

| Date | Commit | Task | Summary | Model | Reviewed by me |
|---|---|---|---|---|---|
| 2026-12-06 | `3eb1d5e` | scaffold | Added AI context files and repo hygiene baseline | Gemini 4 Hydrogen | yes |
| 2026-12-06 | `b16c3b8` | T-001, T-002 | Locked spec in `ai/`, initialized Python 3.12 `uv` skeleton & smoke test | Gemini 4 Hydrogen | yes |
| 2026-12-06 | `3255281` | T-003 | Added Pair Programming gate, Path 3 docs (`D-006`, `D-007`), `models.py`, `prep.py`, `test_prep.py` | Gemini 4 Hydrogen | yes |
| 2026-12-06 | `97ea0ed` | T-004 | Added pluggable `OCRBackend`, `RapidOCRBackend`, `TesseractBackend`, `line_builder.py`, `test_line_builder.py` | Gemini 4 Hydrogen | yes |
| 2026-12-06 | `15a7b84` | T-004b | Added oriented `polygon` preservation, `text_cls` 180° fix, virtual-upright `line_builder` (`D-008`) | Gemini 4 Hydrogen | yes |
| 2026-12-06 | `efc9762` | T-005 | Added Verhoeff/Luhn checksums, typo normalizer, rule detectors (`R1`–`R7`), `test_detectors_rules.py` | Gemini 4 Hydrogen | yes |
| 2026-12-06 | `09ff1f0` | T-006 | Added spatial `Label-Neighbor` detector (`L-N1`–`L-N5`), shared geometry/orientation helpers, `test_label_neighbor.py` | Gemini 4 Hydrogen | yes |
| 2026-12-06 | `0c4e24a` | T-007a | Added disjoint Indian/UI corpus, HF `ai4privacy`/`WebPII` adapters, Colab `LayoutLMv3` INT8 ONNX script | Gemini 4 Hydrogen | yes |
| 2026-12-06 | `343360d` | T-007b | Approved `tokenizers`+`onnxruntime`; added `multimodal.py` (`LayoutLMv3` ONNX), `ner.py`, `test_multimodal.py` | Gemini 4 Hydrogen | yes |
| 2026-12-06 | `dafeb91` | T-008 | Added BlazeFace Tasks API (`L-FQ1`–`L-FQ3`), Haar fallback, multi-QR detector, `test_faces_qr.py` | Gemini 4 Hydrogen | yes |
| 2026-12-07 | `6ecfe9e` | T-009 | Added basis-padded black masking, pixelate+blur faces, Zero-Leak verifier (`L-MV1`–`L-MV4`) | Gemini 4 Hydrogen | yes |
| 2026-12-07 | `64fd3fd` | T-010 | Added `RedactionPipeline`, `pii-redact` CLI, cross-layer dedup, remediation, `test_pipeline_e2e.py` | Gemini 4 Hydrogen | yes |
| 2026-12-10 | `806957b` | T-011 | Added disjoint `benchmark.py`, Colab `LayoutLMv3` notebook, and holdout artifacts | Gemini 4 Hydrogen | yes |
| 2026-12-10 | `18496a6` | T-012 | Added zero-telemetry Streamlit showcase UI (`ui_app.py`, `ui_helpers.py`) and tests | Gemini 4 Hydrogen | yes |
| 2026-12-10 | `26c11ec` | swarm-upgrade | Added `YOLO26n` ONNX detector, `.env` value slicing, `RapidOCR` 180° fix, cropped verification, and technical docs | Gemini 4 Hydrogen | yes |
| 2026-12-10 | `HEAD` | viva-prep | Added `scripts/select_viva_images.py` + tests, curated Top-6 validation set (1,113 archived), redesigned `docs/viva_presentation.html`, added `docs/viva_guide.html`, `docs/VIVA_QUESTIONS_AND_ANSWERS.md`, `docs/PRESENTATION_SCRIPT.md` | Gemini 4 Hydrogen | yes |
| 2026-12-10 | `HEAD` | viva-study-guide | Added `docs/COMPUTER_VISION_VIVA_STUDY_GUIDE.md` covering project CV concepts, both training workflows, metrics, viva topics, and the unresolved YOLO output-shape mismatch | Gemini 4 Hydrogen | no |
