# On-Device Visual PII & Credential Redactor

A **100% offline, on-device privacy gate** for screenshots, terminal captures, `.env` dumps, and document/ID photos (`PNG` / `JPG` / `WebP`). Before an image leaves your machine (for example, to a cloud AI assistant or browser agent), the pipeline detects sensitive text, credentials, QR codes, and human faces, masks them irreversibly, verifies zero residual leaks, and emits a secret-free `RedactionAuditLog`.

---

## Documentation Index

- **[Viva Presentation Deck](docs/viva_presentation.html)** — Visual 16-slide interactive presentation with custom SVG diagrams, mode/showcase toggles, Speaker Notes (`N`), Slide Grid (`G`), and Fullscreen (`F`).
- **[Visual Viva Study Guide](docs/viva_guide.html)** — Interactive layer explorer, CV & math visual cheat-sheet, and filterable examiner Q&A flashcards.
- **[Viva Questions & Answers](docs/VIVA_QUESTIONS_AND_ANSWERS.md)** & **[Presentation Script](docs/PRESENTATION_SCRIPT.md)** — Structured examiner defense Q&A and slide-by-slide spoken script.
- **[Complete Project Guide](docs/PROJECT_COMPLETE_GUIDE.md)** — Master study & presentation handbook covering the threat model, coordinate math, Verhoeff/Luhn/entropy formulas, virtual-upright OCR line clustering, `LayoutLMv3` ONNX, `YOLO26`, masking/verification optimization, and CLI/UI usage.
- **[Technology Stack](docs/TECHNOLOGY_STACK.md)** — Every runtime, ML, OCR, CV, UI, and dev package with versions, rationale, and offline/zero-telemetry guarantees.
- **[Model Training & Benchmark Report](docs/MODEL_TRAINING_REPORT.md)** — Tesla T4 `LayoutLMv3-base` fine-tuning (`0.0151` $\rightarrow$ `0.9750` INT8 ONNX F1), `2.03x` quantization compression, `T-011` `fast` vs `full` benchmarks, and `YOLO26` Government ID upgrade path.

---

## 4-Layer Local Architecture

```mermaid
flowchart LR
    Img["Input Screenshot / Photo"] --> Prep["Layer 0: Image Prep\nEXIF + 2x Upscale + Dark-Mode CLAHE"]
    Prep --> OCR["Layer 1: Pluggable OCR\nRapidOCR (Primary) / Tesseract 5\n+ Virtual-Upright Line Builder"]
    OCR --> Rules["Layer 2: Deterministic Core\nVerhoeff, Luhn, PAN, API Keys,\nEntropy & Label-Neighbor Slicing"]
    OCR --> MM["Layer 3A: Multimodal AI\nLayoutLMv3 INT8 ONNX (235.7 MB)\n(or Presidio/spaCy Baseline)"]
    Prep --> MM
    Prep --> Vis["Layer 3B: Visual PII\nMediaPipe BlazeFace / Haar,\nMulti-QR & YOLO26 ONNX"]
    Rules --> Mask["Layer 4: Mask & Zero-Leak Verify\nIrreversible Redaction + Re-Scan"]
    MM --> Mask
    Vis --> Mask
    Mask --> Out["Sanitized Image + Secret-Free Audit JSON"]
```

---

## Verified Key Results

### `LayoutLMv3-base` Fine-Tuning & INT8 ONNX (`docs/artifacts/metrics.json`)
Trained on a hybrid `2,000`-train / `350`-val / `200`-disjoint-holdout corpus (synthetic Indian/UI layouts + `ai4privacy/pii-masking-300k` renders) on a Tesla T4 GPU:

| Stage | Holdout Precision | Holdout Recall | Holdout F1 (`seqeval`) | Artifact Size |
|---|---|---|---|---|
| Untrained Pre-Trained Head | `0.0101` | `0.0302` | `0.0151` | — |
| Fine-Tuned PyTorch (FP16/FP32) | `0.9971` | `0.9971` | `0.9971` | `478.48 MB` (FP32 ONNX) |
| **Fine-Tuned INT8 ONNX** | `0.9688` | `0.9813` | **`0.9750`** | **`235.68 MB`** (`2.03x` smaller, `98.55%` parity) |

### End-to-End Pipeline Benchmark (`T-011`, `docs/artifacts/benchmark_results.json`)

| Mode | Precision | Recall | F1 Score | Pixel Redacted | p50 Latency |
|---|---|---|---|---|---|
| `fast` (Rules + Label-Neighbor + Faces/QR) | `0.9200` | `0.5476` | `0.6866` | `54.76%` | `5,532.53 ms` |
| **`full`** (`fast` + `LayoutLMv3` INT8 ONNX) | `0.8810` | `0.8810` | **`0.8810`** | **`85.71%`** | `10,039.35 ms` |

---

## Quickstart

### 1. Environment Setup (Python `3.12` via `uv`)
```bash
uv sync --offline
```

### 2. CLI Redaction (`pii-redact`)
```bash
uv run pii-redact path/to/screenshot.png --out safe.png --audit audit.json --mode auto --style placeholder
```
- Modes: `auto` (default), `fast` (deterministic + faces/QR only), `full` (requires `models/pii_ner_onnx/`).
- Replacement styles (`--style` / `-s`): `placeholder` (default label-preserving `<TAG>` badges) or `black` (solid black boxes).
- Verification: fast cropped single-pass grayscale verification by default (`--strict-verify` for full-image re-scan).
- OCR engines: `--ocr rapidocr` (default) or `--ocr tesseract`.
- In-place safety: refuses to overwrite the input path unless `--in-place` is passed.

### 3. Interactive Streamlit Showcase UI
```bash
uv run streamlit run src/pii_redactor/ui_app.py
```
Includes synthetic demo presets (zero real PII), in-memory upload filtering, color-coded layer overlays, stage latency charts, and training/benchmark proof visualizations (`gatherUsageStats = false`).

### 4. Benchmark & Test Suite
```bash
uv run python -m pii_redactor.benchmark --count 8 --mode both --out-json docs/artifacts/benchmark_results.json
uv run --no-sync pytest
uv run --no-sync ruff check src tests
uv run --no-sync mypy src
```
