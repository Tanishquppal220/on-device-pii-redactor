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
- [ ] T-003 Core data models & image preprocessor
  - Goal: Implement `BoundingBox`, `WordBox`, `TextLine`, `Detection`, `RedactionAuditLog`, and image prep (upscale + dark-mode luminance normalization with scale tracking).
  - Files likely touched: `src/pii_redactor/models.py`, `src/pii_redactor/prep.py`, `tests/test_prep.py`
  - Done when: Models reject raw PII in audit JSON and prep preserves exact coordinate mapping back to original pixels.

## Next
- [ ] T-004 Pluggable `OCRBackend` & line reconstruction
  - Goal: Define `OCRBackend` protocol (`RapidOCRBackend`, `TesseractBackend`) and horizontal line grouping with character-offset-to-`WordBox` mapping.
  - Files likely touched: `src/pii_redactor/ocr/base.py`, `src/pii_redactor/ocr/rapidocr_backend.py`, `src/pii_redactor/ocr/tesseract_backend.py`, `src/pii_redactor/ocr/line_builder.py`, `tests/test_line_builder.py`
  - Done when: Spaced strings like `2341 5678 9012` reconstruct into one line and slice cleanly back to constituent `WordBox` items.
- [ ] T-005 Deterministic rules, checksums & OCR typo tolerance
  - Goal: Implement Verhoeff (Aadhaar), Luhn (cards), PAN/Email/Phone/API-key regexes, Shannon entropy, and `O→0`/`I/l→1`/`S→5` normalization on temporary copies.
  - Files likely touched: `src/pii_redactor/detectors/checksums.py`, `src/pii_redactor/detectors/patterns.py`, `tests/test_detectors_rules.py`
  - Done when: Valid/typo-perturbed synthetic IDs pass and random 12–16 digit order IDs are rejected.
- [ ] T-006 Spatial Label-Neighbor secret detector
  - Goal: Flag value boxes directly to the right of or below trigger labels (`Password`, `PIN`, `CVV`, `OTP`, `API Key`, `Secret`).
  - Files likely touched: `src/pii_redactor/detectors/label_neighbor.py`, `tests/test_label_neighbor.py`
  - Done when: Both inline (`Password: abc`) and stacked form layouts are flagged without redacting the label itself.
- [ ] T-007 Local NER unstructured PII detector
  - Goal: Integrate Presidio + spaCy `en_core_web_sm` locally on reconstructed lines and map entity spans back to `WordBox` coordinates.
  - Files likely touched: `src/pii_redactor/detectors/ner.py`, `tests/test_ner.py`
  - Done when: Names, addresses, and organizations are detected offline and mapped to exact pixel boxes.
- [ ] T-008 Local MediaPipe BlazeFace face detector
  - Goal: Detect faces in screenshots (avatars, ID photos, thumbnails) locally with BlazeFace and return pixel `BoundingBox` detections.
  - Files likely touched: `src/pii_redactor/detectors/faces.py`, `tests/test_faces.py`
  - Done when: Synthetic/test face images yield accurate clamped pixel boxes offline.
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
