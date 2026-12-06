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
- [ ] T-004 Pluggable `OCRBackend` & line reconstruction
  - Goal: Define `OCRBackend` protocol (`RapidOCRBackend`, `TesseractBackend`) and horizontal line grouping with character-offset-to-`WordBox` mapping.
  - Files likely touched: `src/pii_redactor/ocr/base.py`, `src/pii_redactor/ocr/rapidocr_backend.py`, `src/pii_redactor/ocr/tesseract_backend.py`, `src/pii_redactor/ocr/line_builder.py`, `tests/test_line_builder.py`
  - Done when: Spaced strings like `2341 5678 9012` reconstruct into one line and slice cleanly back to constituent `WordBox` items.

## Next
- [ ] T-005 Deterministic rules, checksums & OCR typo tolerance
  - Goal: Implement Verhoeff (Aadhaar), Luhn (cards), PAN/Email/Phone/API-key regexes, Shannon entropy, and `O→0`/`I/l→1`/`S→5` normalization on temporary copies.
  - Files likely touched: `src/pii_redactor/detectors/checksums.py`, `src/pii_redactor/detectors/patterns.py`, `tests/test_detectors_rules.py`
  - Done when: Valid/typo-perturbed synthetic IDs pass and random 12–16 digit order IDs are rejected.
- [ ] T-006 Spatial Label-Neighbor secret detector
  - Goal: Flag value boxes directly to the right of or below trigger labels (`Password`, `PIN`, `CVV`, `OTP`, `API Key`, `Secret`).
  - Files likely touched: `src/pii_redactor/detectors/label_neighbor.py`, `tests/test_label_neighbor.py`
  - Done when: Both inline (`Password: abc`) and stacked form layouts are flagged without redacting the label itself.
- [ ] T-007a Colab `LayoutLMv3` fine-tuning & synthetic UI corpus generator
  - Goal: Build disjoint synthetic UI/KYC screenshot+OCR dataset generator (`training/`) and Google Colab script that fine-tunes `microsoft/layoutlmv3-base`, evaluates Before vs. After F1, and exports INT8 ONNX bundle (`models/pii_ner_onnx/`).
  - Files likely touched: `training/generate_layout_corpus.py`, `training/colab_finetune_layoutlmv3.py`, `tests/test_training_corpus.py`
  - Done when: Disjoint train/val/test corpus generates cleanly and Colab script produces verified `model.int8.onnx` + `metrics.json`.
- [ ] T-007b Local multimodal `LayoutLMv3` ONNX & Presidio baseline detector
  - Goal: Integrate offline `onnxruntime` `LayoutLMv3` backend (image patches + normalized 2D boxes + tokens) with Presidio/spaCy as a selectable baseline for benchmarking.
  - Files likely touched: `src/pii_redactor/detectors/multimodal.py`, `src/pii_redactor/detectors/ner.py`, `tests/test_multimodal.py`
  - Done when: Local INT8 ONNX model (or mock/fixture ONNX test) runs offline and maps box/token predictions back to `WordBox` pixels.
- [ ] T-008 Local MediaPipe BlazeFace & QR code detector
  - Goal: Detect faces (BlazeFace) and QR codes (`cv2.QRCodeDetector`) in screenshots locally and return clamped pixel `BoundingBox` detections.
  - Files likely touched: `src/pii_redactor/detectors/faces.py`, `src/pii_redactor/detectors/qr.py`, `tests/test_faces_qr.py`
  - Done when: Synthetic/test face and QR images yield accurate clamped pixel boxes offline.
- [ ] T-009 Pixel masking & Zero-Leak Verification pass
  - Goal: Implement OpenCV padded black boxes, pixelate+Gaussian face blur, and a second-pass re-scan verifying zero readable leaks remain.
  - Files likely touched: `src/pii_redactor/masking.py`, `src/pii_redactor/verifier.py`, `tests/test_masking_verifier.py`
  - Done when: Redacted images pass zero-leak re-scan and intentional unmasked text triggers verification failure.
- [ ] T-010 End-to-end pipeline & `pii-redact` CLI
  - Goal: Wire all 4 layers into `pipeline.py` and `cli.py` outputting sanitized PNG/JPG plus secret-free `RedactionAuditLog` JSON.
  - Files likely touched: `src/pii_redactor/pipeline.py`, `src/pii_redactor/cli.py`, `tests/test_pipeline_e2e.py`
  - Done when: Running `pii-redact` on a synthetic screenshot produces redacted image + secret-free audit log + `zero_leak_passed=true`.
- [ ] T-011 Synthetic benchmark generator & evaluator
  - Goal: Generate synthetic UI screenshots with planted fake PII/credentials/faces and measure Precision, Recall, F1, zero-leak rate, and ms/image.
  - Files likely touched: `src/pii_redactor/benchmark.py`, `tests/test_benchmark.py`
  - Done when: Benchmark command prints per-class Precision/Recall/F1 and CPU latency metrics.

## Later / ideas
- [ ] T-012 Optional local FastAPI HTTP sidecar for AI browser agents (requires `fastapi` + `uvicorn` approval in `DEPENDENCIES.md`).

## Done
- [x] T-001 Define project purpose, constraints, architecture, and data flow
- [x] T-002 Select tech stack, approve dependencies, and initialize Python 3.12 skeleton (`uv`)
- [x] T-003 Core data models & image preprocessor (`models.py`, `prep.py`, `test_prep.py`)
