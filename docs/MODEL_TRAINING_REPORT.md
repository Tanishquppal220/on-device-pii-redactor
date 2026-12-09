# Model Training & Benchmark Evaluation Report

This report documents the end-to-end training, quantization, parity verification, and pipeline benchmarking of our on-device multimodal AI stack, backed by verified artifacts in [docs/artifacts/](artifacts/).

---

## 1. Executive Summary

| Metric | Untrained `LayoutLMv3` Head | Fine-Tuned PyTorch (FP16/FP32) | Exported **INT8 ONNX** (`CPUExecutionProvider`) |
|---|---|---|---|
| **Disjoint Holdout Precision** | `0.0101` | `0.9971` | `0.9688` |
| **Disjoint Holdout Recall** | `0.0302` | `0.9971` | `0.9813` |
| **Disjoint Holdout F1 (`seqeval`)** | **`0.0151`** | **`0.9971`** | **`0.9750`** (`+0.9599` vs baseline) |
| **Model Artifact Size** | — | `478.48 MB` (FP32 ONNX) | **`235.68 MB`** (`2.03x` smaller) |
| **INT8 vs PyTorch Token Parity** | — | `1.0000` | **`98.55%`** (`0.9855`) |
| **Runtime Dependencies** | — | `torch` + `transformers` | **`onnxruntime` + `tokenizers` only** |

At the full end-to-end screenshot level (`T-011` benchmark across 8 disjoint synthetic light/dark/rotated screenshots), adding the fine-tuned `LayoutLMv3` INT8 ONNX model (`full` mode) boosts:
- **Overall Pipeline F1:** `0.6866` (`fast`) $\rightarrow$ **`0.8810`** (`full`)
- **True Ground-Truth Pixel Coverage:** `54.76%` (`fast`) $\rightarrow$ **`85.71%`** (`full`), reducing true pixel leaks on unstructured names/addresses/orgs from `45.24%` down to `14.29%`.

---

## 2. Why Multimodal `LayoutLMv3` Instead of Text-Only NER?

Pure text-only NER engines (such as `spaCy` / `Presidio`) see only a flat 1D string and fail on real-world UI screenshots:
1. **Unlabeled Multi-Line Addresses:** A KYC card often prints `"504 Hiranandani Gardens, Powai"` above `"Mumbai 400076"` with no `"Address:"` label.
2. **Columnar Tables:** A bank table places headers (`Beneficiary`, `Bank`, `Branch`) at `y=68` and cell values far below at `y=125`.
3. **Icon-Only Secret Fields:** Developer portals often display a lock/key icon (`[*]`) next to a password or token rather than English words like `"Password:"`.
4. **Domain Shift:** Standard `en_core_web_sm` misses Indian names, Indian street formats, and non-dictionary tokens embedded in dark-mode UIs.

**`microsoft/layoutlmv3-base`** solves this by attending jointly over three aligned modalities:
- **Text tokens** (RoBERTa-style BPE `input_ids`, `max_length = 512`)
- **2D Layout Boxes** (`bbox` normalized to `[0..1000]` integer coordinates `(x1, y1, x2, y2)`)
- **Visual Patch Embeddings** (`pixel_values` resized to `224x224` RGB, normalized with `mean=[0.5, 0.5, 0.5]`, `std=[0.5, 0.5, 0.5]`)

---

## 3. Hybrid Dataset & Zero-Leakage Split Isolation

To prevent train/evaluation memorization (`L-FT4`), synthetic entities in `training/generate_layout_corpus.py` (`SPLIT_POOLS`) are **strictly disjoint** across `train`, `val`, and `test_holdout` (and `src/pii_redactor/benchmark.py` uses a fourth completely disjoint pool `_BENCH_PERSONS`, `_BENCH_STREETS`, `_BENCH_CITIES`, `_BENCH_ORGS`, `_BENCH_SECRETS`).

### 3.1 Dataset Split Counts (`docs/artifacts/metrics.json`)

| Split | Total Samples | Synthetic Indian/UI Renders | `ai4privacy/pii-masking-300k` UI Renders | Purpose |
|---|---|---|---|---|
| **Train** | `2,000` | `1,000` | `1,000` | Fine-tuning gradients |
| **Validation** | `350` | `200` | `150` | Best-checkpoint selection per epoch |
| **Holdout Test** | **`200`** | `200` | `0` | Strictly unseen UI layouts & entities (`test_holdout`) |

### 3.2 Canonical BIO Label Schema (`docs/artifacts/label_map.json`)

Nine BIO token-classification tags (`LABEL2ID` / `ID2LABEL`):
- `0`: `O`
- `1`, `2`: `B-PERSON`, `I-PERSON`
- `3`, `4`: `B-ADDRESS`, `I-ADDRESS`
- `5`, `6`: `B-ORG`, `I-ORG`
- `7`, `8`: `B-SECRET`, `I-SECRET`

### 3.3 Data Generation & Normalization Pipelines
1. **Synthetic Indian/UI Corpus (`training/generate_layout_corpus.py`):**
   - Renders 4 realistic UI templates (`kyc_card`, `bank_table`, `dev_settings`, `support_chat`) across resolutions `(820, 520)`, `(900, 600)`, `(760, 480)`.
   - Mixes light mode and dark mode (`45%` probability) and applies random geometric skew (`[-5°, +5°]` on `40%` of samples), transforming word boxes via `_rotate_boxes()` and normalizing to `[0..1000]`.
2. **Hugging Face Adapter (`training/hf_dataset_adapter.py`):**
   - Streams `ai4privacy/pii-masking-300k` (character-span annotations), normalizes heterogeneous tags (e.g., `firstname`, `surname`, `streetaddress`, `zipcode`, `companyname`, `password`, `api_key`) via `_ENTITY_ALIAS_MAP`, assigns BIO tags per whitespace token, and renders wrapped multi-line light/dark UI card PNGs via `_render_tagged_words_to_ui()` (`840x560`).
   - Also provides `adapt_visual_hf_record()` for pre-boxed visual datasets (e.g., `WebPII/webpii` or FUNSD-style schemas).

---

## 4. Training Setup & Convergence (`Tesla T4` Colab Run)

### 4.1 Hyperparameters (`docs/artifacts/metrics.json`)

| Parameter | Value |
|---|---|
| Base Checkpoint | `microsoft/layoutlmv3-base` |
| Hardware | NVIDIA `Tesla T4` (`fp16 = true`) |
| Epochs | `4` |
| Batch Size (train & eval) | `8` |
| Learning Rate | `3e-05` (linear decay with `0.1` warmup ratio) |
| Weight Decay | `0.01` |
| Max Sequence Length | `512` |
| Total Training Time | `663.92 s` (~11.1 minutes; Trainer runtime `663.29 s`, `12.061 samples/s`) |
| Total Training Steps | `1,000` (`250` steps/epoch) |

### 4.2 Training Curves & Epoch Validation Progression

| Epoch | Step | Training Loss (at epoch end) | Eval Loss | Eval Precision | Eval Recall | Eval F1 |
|---|---|---|---|---|---|---|
| `0.1` | `25` | `1.9100` | — | — | — | — |
| `1.0` | `250` | `0.0386` | `0.0514` | `0.9253` | `0.9074` | `0.9163` |
| `2.0` | `500` | `0.0286` | `0.0350` | `0.9595` | `0.9585` | `0.9590` |
| `3.0` | `750` | `0.0162` | `0.0396` | `0.9683` | `0.9431` | `0.9555` |
| **`4.0`** | **`1,000`** | `0.0260` (mean `0.1025`) | **`0.0331`** | **`0.9734`** | **`0.9537`** | **`0.9635`** |

![Training Loss & Validation F1 Curves](artifacts/training_curves.png)

---

## 5. Disjoint Holdout Evaluation & INT8 Quantization Parity

All numbers below are evaluated on the strictly disjoint `200`-image `test_holdout` set (`200` `PERSON`, `201` `ADDRESS`, `200` `ORG`, `95` `SECRET` spans) recorded in [docs/artifacts/metrics.json](artifacts/metrics.json):

### 5.1 Per-Entity Holdout Comparison

| Entity Class (Support) | Baseline F1 (Untrained Head) | Fine-Tuned PyTorch F1 | Fine-Tuned INT8 ONNX P / R / **F1** |
|---|---|---|---|
| `PERSON` (`200`) | `0.0000` | `0.9950` | `0.9750` / `0.9750` / **`0.9750`** |
| `ADDRESS` (`201`) | `0.0000` | `1.0000` | `0.9710` / `1.0000` / **`0.9853`** |
| `ORG` (`200`) | `0.0459` | `0.9950` | `0.9458` / `0.9600` / **`0.9529`** |
| `SECRET` (`95`) | `0.0078` | `1.0000` | `1.0000` / `1.0000` / **`1.0000`** |
| **Overall (`696` entities)** | **`0.0151`** (`P=0.0101, R=0.0302`) | **`0.9971`** (`P=0.9971, R=0.9971`) | `0.9688` / `0.9813` / **`0.9750`** |

![Before vs After Fine-Tuning F1](artifacts/before_after_f1.png)

### 5.2 ONNX Export & Dynamic INT8 Quantization Stats

Exported via `_export_and_quantize_onnx()` in `training/colab_finetune_layoutlmv3.py`:
- **ONNX Opset:** `17` with dynamic `batch` and `seq` axes (`input_ids`, `attention_mask`, `bbox`, `pixel_values` $\rightarrow$ `logits`).
- **Quantization:** `onnxruntime.quantization.quantize_dynamic(..., op_types_to_quantize=["MatMul", "Gemm"], weight_type=QuantType.QInt8, use_external_data_format=False)`.
- **File Size Compression:** `478.48 MB` (FP32) $\rightarrow$ **`235.68 MB`** (self-contained single-file INT8 ONNX, **`2.03x`** reduction).
- **Parity Verification (PyTorch vs INT8 ONNX):**
  - Token-level argmax agreement: **`98.55%`** (`0.9855`)
  - Max absolute logit difference: `5.8146`
  - Holdout ONNX evaluation speed (Colab CPU `InferenceSession`, batch 8): **`2,106.03 ms/image`**

---

## 6. End-to-End Pipeline Benchmark (`T-011`)

Evaluated locally via `python -m pii_redactor.benchmark --count 8 --mode both --out-json docs/artifacts/benchmark_results.json` across 8 disjoint synthetic screenshots (4 templates $\times$ light/dark modes + rotated scenes `bench_0000`..`bench_0007`).

### 6.1 `fast` Mode vs `full` Mode Comparison

| Metric | `fast` Mode (Rules + Label-Neighbor + Faces/QR) | `full` Mode (`fast` + `LayoutLMv3` INT8 ONNX) | Delta |
|---|---|---|---|
| **Overall Precision** | `0.9200` (`TP=23, FP=2`) | `0.8810` (`TP=37, FP=5`) | `-0.0390` |
| **Overall Recall** | `0.5476` (`FN=19`) | **`0.8810`** (`FN=5`) | **`+0.3334`** |
| **Overall F1 Score** | `0.6866` | **`0.8810`** | **`+0.1944`** |
| **True Pixel Redaction Rate** | `54.76%` | **`85.71%`** | **`+30.95%`** |
| **True Pixel Leak Rate** | `45.24%` | **`14.29%`** | **`-30.95%`** |
| **Zero-Leak Verifier Pass Rate** | `100.00%` | `100.00%` | `0.00%` |
| **Cold Start Latency** | `5,049.00 ms` | `10,487.84 ms` | `+5,438.84 ms` |
| **Mean Latency** | `5,974.50 ms` | `10,227.68 ms` | `+4,253.18 ms` |
| **p50 Latency** | `5,532.53 ms` | `10,039.35 ms` | `+4,506.82 ms` |
| **p95 Latency** | `8,817.86 ms` | `12,630.25 ms` | `+3,812.39 ms` |

### 6.2 Per-Category Breakdown (`docs/artifacts/benchmark_results.json`)

| Category | `fast` P / R / F1 (`TP/FP/FN`) | `full` P / R / F1 (`TP/FP/FN`) | Root-Cause Analysis |
|---|---|---|---|
| `AADHAAR` | `1.00 / 1.00 / 1.00` (`4/0/0`) | `1.00 / 1.00 / 1.00` (`4/0/0`) | Verhoeff + OCR typo normalization catches 100% |
| `CREDIT_CARD` | `1.00 / 1.00 / 1.00` (`2/0/0`) | `1.00 / 1.00 / 1.00` (`2/0/0`) | Luhn + IIN/grouping catches 100% |
| `EMAIL` | `1.00 / 1.00 / 1.00` (`4/0/0`) | `1.00 / 1.00 / 1.00` (`4/0/0`) | Exact regex match |
| `PHONE` | `1.00 / 1.00 / 1.00` (`2/0/0`) | `1.00 / 1.00 / 1.00` (`2/0/0`) | Indian & international regexes |
| `PASSWORD` | `1.00 / 1.00 / 1.00` (`4/0/0`) | `1.00 / 1.00 / 1.00` (`4/0/0`) | Label-Neighbor + LayoutLMv3 `SECRET` |
| `QR_CODE` | `1.00 / 1.00 / 1.00` (`2/0/0`) | `1.00 / 1.00 / 1.00` (`2/0/0`) | OpenCV multi-QR + dark-mode invert |
| `PAN` | `1.00 / 0.75 / 0.8571` (`3/0/1`) | `1.00 / 0.75 / 0.8571` (`3/0/1`) | 1 skewed sample had OCR char misread on 1 of the first 5 letters |
| `PERSON` | `0.00 / 0.00 / 0.00` (`0/0/8`) | `1.00 / 0.75 / 0.8571` (`6/0/2`) | Unlabeled names require `LayoutLMv3`; 2 misses on skewed scenes |
| `ADDRESS` | `0.00 / 0.00 / 0.00` (`0/0/6`) | `1.00 / 0.6667 / 0.80` (`4/0/2`) | Multi-line addresses caught by `LayoutLMv3` |
| `ORG` | `0.00 / 0.00 / 0.00` (`0/0/4`) | `1.00 / 1.00 / 1.00` (`4/0/0`) | Caught 100% by `LayoutLMv3` |
| `API_KEY` | `0.50 / 1.00 / 0.6667` (`2/2/0`) | `0.2857 / 1.00 / 0.4444` (`2/5/0`) | URL/docs decoys (`docs.local.test/...` or random session tokens) flagged conservatively as `SECRET`/`high_entropy` |

### 6.3 Verified Showcase Sample (`docs/artifacts/showcase_audit.json`)
On the `880x520` KYC showcase screenshot ([showcase_before.png](artifacts/showcase_before.png) $\rightarrow$ [showcase_after.png](artifacts/showcase_after.png)):
- **Detections:** `1 AADHAAR` (`verhoeff`, `0.99`), `1 PASSWORD` (`label_neighbor`, `0.92`), `2 ADDRESS` (`layoutlmv3_onnx`, `0.9994` & `0.9945`), `1 PERSON` (`layoutlmv3_onnx`, `0.9989`), `1 ORG` (`layoutlmv3_onnx`, `0.9974`).
- **Stage Timings:** `prep=75.69 ms`, `ocr=4,906.79 ms`, `rules=0.51 ms`, `multimodal=1,647.06 ms`, `faces_qr=165.97 ms`, `masking=0.45 ms`, `verification=4,615.02 ms`, `total=11,411.48 ms`.
- **Zero-Leak Result:** `zero_leak_passed: true`, `residual_leaks_count: 0`.

> **Key Bottleneck Observation:** Notice that `verification` alone took **`4,615.02 ms`** (nearly identical to the `4,906.79 ms` initial OCR pass!) because `verify_zero_leak()` previously re-ran a full-image OCR (including dual-pass dark-mode inversion) plus full-image `LayoutLMv3`. On high-resolution dark-mode `.env` screenshots, this doubled the expensive CPU passes and pushed total runtime to **~32 seconds** — directly motivating our cropped verification and `YOLO26` upgrade architecture.

---

## 7. Upgrade Path: `YOLO26` ONNX for Physical Government IDs & Visual PII

While `LayoutLMv3` excels on digital UI screenshots with clean OCR text, **photographed physical Government IDs** (Aadhaar cards, PAN cards, Driving Licenses, Passports) suffer from glare, curved fonts, holograms, stamps, and unlabeled photo/signature zones where OCR alone drops characters.

To solve this cleanly on CPU with **zero `ultralytics` or `torch` runtime imports**, we added an end-to-end **Ultralytics `YOLO26` (`yolo26n.pt`)** training & ONNX inference pipeline:

### 7.1 Training Pipeline (`training/colab_finetune_yolo26_id.ipynb`)
- **Self-Contained `nbformat 4` Notebook (10 cells):** Reads `ROBOFLOW_API_KEY` safely from Google Colab Secrets (`google.colab.userdata.get('ROBOFLOW_API_KEY')`), `os.environ`, or `getpass` (never hardcoded).
- **Datasets Combined:**
  - 5 Roboflow Universe CC BY 4.0 ID/PII datasets: `dony-9gkv6/pii-detection-5q42u-jbbmc`, `raj016/adhaar-pan-8i10k`, `archana-oeaiw/pan-1.8k-jyaxt`, `aksh-3jlrf/driving-license-project-myeri-jnjrv`, `omarsspace-8cswd/passport-dataset-djgq3-etggl`
  - `midv500` open ID card dataset (field-projected YOLO bounding boxes + `convert_to_coco`)
- **Unified 7-Class Schema:** Maps heterogeneous dataset labels into `PERSON_NAME`, `ID_NUMBER`, `DOB`, `ADDRESS`, `PHOTO`, `SIGNATURE`, and `PASSPORT_MRZ`.
- **Training, Evaluation & Export:** Fine-tunes `yolo26n.pt`, compares zero-shot baseline vs. fine-tuned holdout `mAP@50` and Recall, exports **native end-to-end NMS-free ONNX** (`model.export(format="onnx")`, output tensor `[1, 300, 6]`), verifies ONNX Runtime numerical parity, plots training/mAP comparison charts, and packages `id_field_yolo26.zip` (`model.onnx`, `labels.json`, `metrics.json`) for local drop-in under `models/id_field_yolo26/`.

### 7.2 Offline ONNX Runtime Inference (`src/pii_redactor/detectors/vision_fields.py`)
- **`YOLO26IDDetector` (`name = "yolo26_id_onnx"`):** Loads `model.onnx` (or `model.int8.onnx`) + `labels.json` (`YOLO26Config`, default `input_size=640`, `conf_threshold=0.30`; raises `VisionModelNotFoundError` when missing).
- **Letterbox & Un-Letterbox Geometry (`letterbox_image`, `unletterbox_box`):** Preserves aspect ratio with Ultralytics `(114, 114, 114)` padding to `640x640`, normalizes RGB to `float32` `[0, 1]` NCHW, decodes `[1, 300, 6]` NMS-free rows `[x1, y1, x2, y2, conf, cls_id]`, and maps boxes accurately back to `(orig_width, orig_height)` via `(x - pad) / scale`.
- **Label Normalization (`map_label_to_detection_type`):** Maps `id_number`/`aadhaar` $\rightarrow$ `AADHAAR`, `pan` $\rightarrow$ `PAN`, `dl_no`/`driving_license` $\rightarrow$ `DRIVING_LICENSE`, `passport`/`mrz` $\rightarrow$ `PASSPORT`, `person_name`/`name` $\rightarrow$ `PERSON`, `dob` $\rightarrow$ `DOB`, `address` $\rightarrow$ `ADDRESS`, `photo`/`face` $\rightarrow$ `FACE`, `signature` $\rightarrow$ `SIGNATURE`, `qr` $\rightarrow$ `QR_CODE`.
- **Pipeline Auto-Discovery:** `RedactionPipeline.__init__` and `redact_image()` accept `vision_model_dir: Path | str = Path("models/id_field_yolo26")` and via `_resolve_vision_detector()` automatically enable `YOLO26IDDetector` whenever `mode != PipelineMode.FAST` and `is_available()` is `True` (returning `None` cleanly if the bundle has not been extracted yet; priority `55` in `_METHOD_PRIORITY`, tested in `tests/test_vision_fields.py` and `tests/test_pipeline_e2e.py`).

*(Note: GPU training of `yolo26n.pt` on the Roboflow/MIDV500 datasets runs interactively in Colab using the user's `ROBOFLOW_API_KEY`; once trained and extracted to `models/id_field_yolo26/`, `id_field_yolo26/metrics.json` records the live run's exact `mAP@50`.)*
