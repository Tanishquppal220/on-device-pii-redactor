# Technology Stack — On-Device Visual PII & Credential Redactor

> **Design Rule:** Every library in the runtime package (`src/pii_redactor/`) runs **100% locally and offline** on CPU. Cloud LLM SDKs, external inference APIs, and runtime telemetry are explicitly banned in [ai/CONSTRAINTS.md](../ai/CONSTRAINTS.md) and [ai/DEPENDENCIES.md](../ai/DEPENDENCIES.md).

---

## 1. Architectural Stack Overview

```mermaid
flowchart TB
    subgraph Interface["User & Agent Surfaces"]
        CLI["Typer CLI (pii-redact)"]
        PY["Python API (RedactionPipeline / redact_image)"]
        UI["Streamlit Showcase UI (ui_app.py)"]
    end

    subgraph Runtime["100% Offline Local Runtime (Python 3.12 via uv)"]
        PREP["Image Prep: Pillow + OpenCV + NumPy"]
        OCR["Pluggable OCR: RapidOCR (ONNXRuntime) | Tesseract 5"]
        DET_RULES["Deterministic Core: Verhoeff, Luhn, Regex, Shannon Entropy, Label-Neighbor"]
        DET_MM["Multimodal & NER: LayoutLMv3 INT8 (ONNXRuntime + Rust tokenizers) | Presidio + spaCy"]
        DET_VIS["Visual Detectors: MediaPipe BlazeFace + OpenCV Haar + QRCodeDetector + YOLO26 ONNX"]
        MASK["Irreversible Masking & Verification: OpenCV + Cropped/Full Zero-Leak Verifier"]
    end

    subgraph Training["Offline / Colab GPU Training Pipeline (Not Imported at Runtime)"]
        TR_LM["PyTorch + Hugging Face Transformers + Datasets + Seqeval -> INT8 ONNX"]
        TR_YOLO["Ultralytics YOLO26 -> NMS-Free ONNX ([1, 300, 6])"]
    end

    Interface --> Runtime
    Training -. "Exports self-contained ONNX bundles" .-> Runtime
```

---

## 2. Core Runtime & Packaging

| Component | Package / Version | Where Used | Why Chosen & Alternatives Rejected |
|---|---|---|---|
| **Language Runtime** | Python `>=3.12,<3.13` (`.python-version`: `3.12`) | Entire project | Prebuilt binary wheels exist for `mediapipe`, `onnxruntime`, and `spacy` on Python 3.12; newer 3.14 risked source builds (`D-003`). |
| **Package Manager** | `uv` (`pyproject.toml`, `uv.lock`) | Build, env, CLI script | Deterministic lockfile resolution, isolated `.venv`, fast offline sync (`uv sync --offline`). |
| **Data Contracts** | `pydantic >=2.14,<3.0` | `src/pii_redactor/models.py`, `verifier.py` | Frozen `extra="forbid"` schemas (`BoundingBox`, `WordBox`, `TextLine`, `Detection`, `RedactionAuditLog`) enforce structural invariants and secret-free JSON serialization (`repr=False` + custom `__repr__` on `WordBox`/`TextLine`). |
| **CLI Framework** | `typer >=0.29,<1.0` | `src/pii_redactor/cli.py` (`pii-redact`) | Type-annotated CLI options (`--mode`, `--ocr`, `--out`, `--audit`, `--in-place`, `--quiet`), automatic `--help`, clean exit codes (`0` pass, `1` zero-leak fail, `2` usage/missing asset). |

---

## 3. Image Processing & Computer Vision

| Component | Package / Version | Where Used | Technical Role |
|---|---|---|---|
| **Image I/O & EXIF** | `pillow >=12.0,<14.0` | `prep.py`, `pipeline.py`, `ui_helpers.py`, `benchmark.py`, `training/*` | `ImageOps.exif_transpose()` normalizes phone camera orientation; `Image.alpha_composite()` flattens RGBA/LA/palette transparency onto solid white `(255, 255, 255)` before OCR. |
| **Pixel Geometry & Masking** | `opencv-python-headless >=5.1,<6.0` | `prep.py`, `masking.py`, `detectors/faces.py`, `detectors/qr.py`, `detectors/multimodal.py`, `benchmark.py` | Headless (no GUI/X11 dependency). Used for bicubic upscaling (`cv2.INTER_CUBIC`), dark-mode LAB CLAHE enhancement (`clipLimit=2.0`, `tileGridSize=(8, 8)`), affine deskewing (`cv2.getRotationMatrix2D`, `cv2.warpAffine`), polygon fills (`cv2.fillPoly`), irreversible face pixelation + Gaussian blur, and multi-QR detection. |
| **Tensor & Array Math** | `numpy >=2.4,<3.0` | All CV & ONNX modules | Contiguous `uint8` pixel buffers, `float32` image normalization, softmax logit decoding, IoU/coverage metrics, and latency percentiles. |

---

## 4. Local OCR Stack (Pluggable `OCRBackend` Protocol)

Defined in `src/pii_redactor/ocr/base.py`, any engine implementing `extract_words(prepared: PreparedImage) -> list[WordBox]` can be swapped cleanly (`D-004`).

| Backend | Package / Version | Where Used | Why Chosen |
|---|---|---|---|
| **Primary: RapidOCR** | `rapidocr-onnxruntime >=1.4,<2.0` | `ocr/rapidocr_backend.py` | Runs PaddleOCR-family detection + `text_cls` angle classifier + recognition purely on CPU via `onnxruntime` (no PyTorch). Returns 4-point oriented `phrase_poly` and exact per-character `char_polygons` (`return_word_box=True`), enabling diagonal/rotated text preservation (`D-008`). |
| **Secondary: Tesseract 5** | `pytesseract >=0.3.13,<0.4` + system `tesseract 5.5.5` | `ocr/tesseract_backend.py` | Provides an independent, zero-ONNX benchmark/fallback OCR engine via `pytesseract.image_to_data(..., output_type=Output.DICT)` with `--psm 6`. |

### Why RapidOCR over EasyOCR or Tesseract-only?
- **EasyOCR** pulls in full `torch` + `torchvision` (>1.5 GB), violating our lean PyTorch-free runtime goal.
- **Tesseract alone** struggles with dark-mode UI themes, low-contrast terminal screenshots, and rotated/tilted phone photos, and lacks per-character oriented polygons.
- **Dual-pass Dark-Mode Strategy:** When `median_luma < 90.0` (`DARK_MODE_LUMA_THRESHOLD` in `prep.py`), `load_and_prepare()` synthesizes `dark_variant_rgb` (bitwise invert + LAB CLAHE), and `extract_with_dark_fallback()` merges primary and inverted OCR passes via `deduplicate_word_boxes()` (`iou >= 0.5` or `containment >= 0.85`).

---

## 5. Deterministic Rules, Checksums & Spatial Heuristics

Zero external dependencies beyond Python's standard library (`re`, `math`, `collections`, `statistics`, `dataclasses`):

| Subsystem | Modules | Core Capabilities |
|---|---|---|
| **Deterministic Rules & Sub-Word Slicing** | `detectors/base.py`, `checksums.py`, `patterns.py`, `label_neighbor.py` | Verhoeff $D_5$, Luhn mod-10, IIN/BIN prefix tables, OCR digit normalization, Shannon entropy, orientation-aware sub-word `.env` value slicing (`slice_word_geometry`), `env_url_creds` (`_URL_CREDS_RE`). |
| **Masking & Cropped Verification** | `masking.py`, `verifier.py` | `RedactionStyle.PLACEHOLDER` (`<TAG>` deep-slate badges) & `RedactionStyle.BLACK_BOX` (`(0,0,0)`), pixelate+blur faces, `verify_cropped_regions()` fast single-pass grayscale ROI verification + `strict_full_verify` option. |

---

## 6. Local AI / ML Inference Stack (Zero PyTorch at Runtime)

| Model / Engine | Runtime Packages | Model Asset Path | Purpose |
|---|---|---|---|
| **Fine-Tuned `LayoutLMv3-base` (INT8 ONNX)** | `onnxruntime >=1.32,<2.0`, `tokenizers >=0.23,<1.0` | `models/pii_ner_onnx/` (`model.int8.onnx`, `tokenizer.json`, `label_map.json`) | Multimodal token classification fusing **RGB image pixels** (`224x224`), **2D layout bounding boxes** (`[0..1000]`), and **WordPiece/BPE text tokens** (`max_length=512`) for unstructured `PERSON`, `ADDRESS`, `ORG`, and icon-only `SECRET` spans. Using Rust `tokenizers` avoids importing `transformers` or `torch` at runtime (`L-FT3`). |
| **Presidio + spaCy Baseline** | `presidio-analyzer >=2.2,<3.0`, `spacy >=3.8,<4.0` (`en_core_web_sm`) | Local spaCy package (`spacy.util.is_package`) | Offline text-only NLP fallback/baseline (`NERBackend` protocol in `detectors/ner.py`) used in `auto` mode only if the `LayoutLMv3` bundle is absent and `en_core_web_sm` is pre-installed locally. |
| **Visual Detectors** | `mediapipe >=1.3,<2.0`, `opencv-python-headless`, `onnxruntime` | `models/blaze_face_short_range.tflite`, `models/id_field_yolo26/` | `AdaptiveFaceDetector` (BlazeFace Tasks API with safe `HaarCascadeFaceDetector` fallback when OpenCV 5 headless lacks `cv2.CascadeClassifier`/`cv2.data`), `cv2.QRCodeDetector.detectMulti`, and `YOLO26IDDetector` (`[1, 300, 6]` NMS-free ONNX). |

---

## 7. Interactive UI & Developer Quality Tooling

| Category | Tool & Version | Configuration / Location | Purpose |
|---|---|---|---|
| **Showcase UI** | `streamlit >=1.40,<2.0` | `src/pii_redactor/ui_app.py`, `ui_helpers.py`, `.streamlit/config.toml` | Local interactive before/after privacy gate + training & benchmark proof dashboard. Telemetry explicitly disabled (`[browser] gatherUsageStats = false`, `headless = true`, `maxUploadSize = 25` MB). |
| **Testing** | `pytest >=9.2,<10.0` | `tests/` (`testpaths = ["tests"]` in `pyproject.toml`) | Unit, geometry, checksum, corpus, E2E pipeline, benchmark, and Streamlit `AppTest` UI suites. |
| **Linting & Formatting** | `ruff >=0.17,<1.0` | `[tool.ruff]` (`target-version = "py312"`, `line-length = 100`, rules `E, F, I, UP, B, SIM`) | Enforces consistent Python 3.12 idioms, import sorting, and clean style. |
| **Static Type Checking** | `mypy >=2.4,<3.0` | `[tool.mypy]` (`strict = true`, `mypy_path = "src"`) | Strict compile-time verification of all type annotations, `Protocol` interfaces, and NumPy/Pydantic contracts. |

---

## 8. Training-Only vs. Runtime Separation

- **LayoutLMv3 Colab Training:** `transformers>=4.44`, `datasets>=3.0`, `accelerate>=0.34`, `seqeval>=1.2`, `onnx>=1.16`, `onnxscript>=0.1`, `onnxruntime>=1.19` (`QuantType.QInt8`), `torch`, `matplotlib>=3.8`.
- **YOLO26 Colab Training (`training/colab_finetune_yolo26_id.ipynb`):** `ultralytics`, `roboflow`, `midv500`, `pyyaml`, `onnx`, `onnxruntime`, `matplotlib` (reads `ROBOFLOW_API_KEY` solely from Colab Secrets / `os.environ` / `getpass`, never hardcoded).
- **Why this split matters:** Laptop/desktop deployment stays small, fast, offline, and free of multi-gigabyte CUDA/PyTorch/Ultralytics packages while still benefiting from GPU fine-tuned transformer and vision weights exported to standard ONNX.
