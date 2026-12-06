# MODELS — on-device-pii-redactor

> **What this is:** Which AI model built which subsystem. Useful when a bug appears: you know whose habits to suspect, and which model to hand the fix to.

**Default model:** Gemini 4 Hydrogen

| Date | Subsystem / task | Model | Quality (1-5) | Notes (strengths, quirks, mistakes) |
|---|---|---|---|---|
| 2026-12-06 | Project scaffold (`T-001`, `T-002`) | Gemini 4 Hydrogen | | Initialized `ai/` spec, Python 3.12 `uv` env, smoke test |
| 2026-12-06 | Core models & image prep (`T-003`) | Gemini 4 Hydrogen | | Implemented `models.py`, `prep.py`, `test_prep.py` (8 passed, strict `mypy` & `ruff` clean) |
| 2026-12-06 | Pluggable OCR & line builder (`T-004`) | Gemini 4 Hydrogen | | Implemented `ocr/*` (`RapidOCRBackend`, `TesseractBackend`, `line_builder.py`), 15/15 passed |

## Model quirks learned
-
