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

### D-006 — Pair programming & pre-implementation loophole gate (2026-12-06)
- Decision: Before writing implementation code for any `ROADMAP.md` task, present the feature brief and collaboratively identify and resolve loopholes with the user.
- Why: Prevents double work and catches privacy, coordinate-mapping, and edge-case bugs before code is written.
- Alternatives rejected: Jumping straight into coding and fixing architectural loopholes retroactively.
- Chosen by: me
- Status: active

### D-007 — Path 3 Multimodal fine-tuning (`LayoutLMv3` Colab GPU -> INT8 ONNX) + QR detection (2026-12-06)
- Decision: Keep the deterministic core (`T-003`–`T-006`) + MediaPipe BlazeFace + `cv2.QRCodeDetector`, and incorporate a Colab-fine-tuned `microsoft/layoutlmv3-base` model exported to INT8 ONNX (`models/pii_ner_onnx/`) for multimodal (pixels + 2D layout boxes + OCR text) PII classification on CPU via `onnxruntime`.
- Why: Gives genuine multimodal Computer Vision + NLP fine-tuning for layout-dependent secrets (tables, multi-line addresses, icon-only fields, KYC cards) while keeping laptop inference 100% offline and PyTorch-free.
- Alternatives rejected: Text-only NER alone (misses 2D UI layout cues and feels purely NLP), or running unquantized PyTorch at runtime (too heavy).
- Chosen by: both
- Status: active

### D-008 — Oriented-polygon preservation & virtual-upright coordinate deskewing (`T-004b`, 2026-12-06)
- Decision: Store optional 4-corner `polygon` on `WordBox`/`Detection`, batch-check `RapidOCR.text_cls` to un-reverse `char_polygons` on 90°/135°/180° crops, and cluster `TextLine`s in a virtual-upright rotated coordinate frame per orientation bucket.
- Why: Phone photos at 45°/60°/90°/180° must reconstruct diagonal/vertical words accurately and mask tightly with `cv2.fillPoly` without double-rotating or blurring the user's original image.
- Alternatives rejected: Rotating/un-rotating raster pixels (degrades quality and crops corners) or axis-aligned bounding boxes only (breaks diagonal line grouping).
- Chosen by: both
- Status: active

### D-009 — Archive unselected YOLO validation images & keep Top-6 viva previews untracked (2026-12-10)
- Decision: Move the 1,113 unselected validation images from `training/yolo/images/` to `training/yolo/images_archive/` (keeping only the 6 visually verified winners in `training/yolo/images/`), and keep `viva_preview/` images under gitignored `training/yolo/`.
- Why: Satisfies live viva validation (only 6 files in `training/yolo/images/`) without destroying the full 1,119-image dataset or violating `ai/CONSTRAINTS.md` against committing raw dataset ID photos.
- Alternatives rejected: Permanently deleting 1,113 images or committing raw Roboflow/MIDV500 images under `docs/artifacts/`.
- Chosen by: both
- Status: active
