# DECISIONS — on-device-pii-redactor

> **What this is:** A log of WHY a library, pattern, or approach was chosen — not just what. Prevents the AI (or future me) from silently reversing a deliberate choice.
> **Rule:** Append-only. To change a decision, add a new entry that supersedes the old one.

## Template
```
### D-000 — Title (YYYY-MM-DD)
- Decision:
- Why:
- Alternatives rejected (and why):
- Chosen by: me / Gemini 4 Hydrogen / both
- Status: active | superseded by D-xxx
```

## Log
### D-001 — Project scaffolded with AI context files (2026-12-06)
- Decision: Keep AI context in `ai/` plus a root agent file (`AGENTS.md`).
- Why: Fresh agent sessions need the same ground truth every time.
- Alternatives rejected: Relying on chat history only.
- Chosen by: me
- Status: active

### D-002 — Stack-agnostic repository hygiene baseline (2026-12-06)
- Decision: Initialize `.gitignore`, `.gitattributes`, `.editorconfig`, and `README.md` before selecting a language or framework.
- Why: Ensures consistent line endings, editor formatting, and secret exclusion from the first commit without prematurely locking in a tech stack.
- Alternatives rejected: Waiting to add git/editor hygiene until after stack scaffolding.
- Chosen by: both
- Status: active

### D-003 — Pin Python 3.12 via `uv` (2026-12-06)
- Decision: Pin `.python-version` to `3.12` and manage dependencies with `uv` (`pyproject.toml`).
- Why: System Python is `3.14.10`, whereas CV/ML packages (`mediapipe`, `onnxruntime`, `spacy`) have mature prebuilt wheels on Python 3.12 (`cpython-3.12.13` already installed locally).
- Alternatives rejected: Running on Python 3.14 (risk of source builds / missing binary wheels).
- Chosen by: both
- Status: active

### D-004 — Pluggable `OCRBackend` protocol with `rapidocr-onnxruntime` primary (2026-12-06)
- Decision: Define a pluggable `OCRBackend` protocol (`ocr/base.py`), defaulting to `rapidocr-onnxruntime` (CPU ONNX) with `pytesseract` (`tesseract 5.5.5`) as a secondary/benchmark backend.
- Why: Keeps OCR swappable for accuracy/latency comparisons while giving strong dark-mode and small-UI-font recognition without PyTorch overhead.
- Alternatives rejected: Hardcoding a single OCR engine (`easyocr` or `tesseract` alone).
- Chosen by: both
- Status: active

### D-005 — Irreversible masking strategy: black boxes for text, pixelate + Gaussian blur for faces (2026-12-06)
- Decision: Redact sensitive text with padded solid black OpenCV rectangles and human faces with downscale-upscale pixelation plus heavy Gaussian blur.
- Why: Solid black rectangles prevent un-blurring/reconstruction of text, while pixelate+Gaussian blur permanently anonymizes faces while keeping them visually distinct from text masks.
- Alternatives rejected: Light Gaussian blur alone (reversible/less secure).
- Chosen by: both
- Status: active
