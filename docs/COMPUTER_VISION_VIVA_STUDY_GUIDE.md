# Computer Vision Viva Study Guide

For the **On-Device Visual PII & Credential Redactor**. This guide follows the checked-in implementation, model reports, and Colab training notebooks; it is not a general computer-vision textbook.

## 1. The 60-second project explanation

> This is a local computer-vision privacy pipeline for screenshots and identity-document images. It normalizes image pixels, uses OCR to recover text and geometry, combines rule-based and learned detectors to find sensitive regions, then overwrites those pixels and scans the result for residuals. OCR, spatial layout, and visual object detection complement one another: OCR finds readable text, LayoutLMv3 uses text plus page layout and image appearance, and YOLO26 detects fields such as ID numbers, portraits, and signatures. Learned text/field models run locally through ONNX Runtime, while face detection uses local MediaPipe/Haar components; no cloud inference is needed. The verifier is an important safeguard, but—as with any detector—it cannot mathematically guarantee that every possible secret was found.

## 2. Know the pipeline in order

```text
Image
  -> normalize orientation, color, size, and dark-mode contrast
  -> OCR words + polygons, then reconstruct lines and reading geometry
  -> deterministic rules + LayoutLMv3 + YOLO26 + face/QR detectors
  -> deduplicate detections while preserving independent visual detections
  -> overwrite sensitive pixels
  -> re-scan redacted regions; remediate residuals if found
  -> sanitized image + secret-free audit summary
```

The implementation’s conceptual CV layers are preprocessing, OCR/geometry, detection, and masking/verification. Deterministic checks and learned detectors cooperate in the detection stage; they are not competing replacements for OCR.

## 3. Computer-vision concepts to study

### Image preprocessing and coordinate systems

- **EXIF orientation:** phone photos can store rotation in metadata. `ImageOps.exif_transpose()` makes the pixel grid upright before later stages use it.
- **Color and alpha:** images are normalized to RGB; transparent pixels are composited onto white so OCR sees a defined background.
- **Image-size safety:** preprocessing rejects images above 40 million pixels. This limits excessive memory use from very large or decompression-bomb images.
- **Upscaling:** small images may be enlarged with bicubic interpolation, capped at 2x and a 2,800-pixel long edge. Upscaling can make small characters easier for OCR to process, but it does not restore detail that was never captured.
- **Dark mode:** if median grayscale luminance is below 90, the pipeline creates an inverted image and applies CLAHE to the LAB lightness channel. OCR can use this alternate view; detections still need to map back to the original image.
- **Coordinates:** detector boxes must use the same coordinate system as the image being masked. The pipeline tracks resize scales and maps OCR coordinates back to original pixels. YOLO uses aspect-preserving **letterboxing** to 640 × 640 with padding value `(114, 114, 114)`; `unletterbox_box()` removes the padding and scale to recover original-image coordinates.
- **Why coordinate accuracy matters:** a correct label with a box shifted by a few pixels can leave readable text outside the mask. Clamping, scale tracking, and conservative box rounding reduce this risk.

### OCR and spatial geometry

- **OCR (optical character recognition)** converts visible text pixels into text plus locations and confidence. Here, OCR supplies word boxes, oriented polygons, and, where available, per-character polygons for precise sub-word masks.
- **Why not sort everything by y-coordinate?** On tilted photos, words in one physical row have different y-values; columns can also overlap vertically. The line builder groups words by baseline orientation, projects their polygon points into a virtual-upright coordinate frame, then groups rows by vertical overlap and splits large horizontal gaps.
- **Why keep polygons?** Axis-aligned rectangles can include too much neighboring content or miss rotated text. Oriented polygons preserve the actual text shape and reading direction.
- **Dark-mode fallback:** RapidOCR can run on both the regular and enhanced dark-mode views; overlapping word detections are deduplicated. Tesseract is an optional alternate OCR backend.
- **Limitations:** OCR can confuse characters, miss tiny or blurred text, and degrade with glare, unusual fonts, or unsupported scripts. A larger image is not automatically a more accurate OCR result.

### Detection methods: know what each contributes

| Method | Input and output | Best suited for | Important distinction |
|---|---|---|---|
| Regex/checksums/entropy | OCR text to typed text detections | Structured IDs, email, cards, phone numbers, credential-like strings | Deterministic and explainable; usually needs OCR text first |
| Label-neighbor rules | OCR text plus 2D proximity | Values near labels such as “Password” or “Account” | Uses spatial context rather than only a flat string |
| LayoutLMv3 | Text tokens + 2D word boxes + image pixels to BIO token labels | Unstructured names, addresses, organizations, and secrets in UI layouts | Multimodal token classification, not a conventional object detector |
| YOLO26 | Image pixels to class-labelled bounding boxes | Fields and visual regions on photographed identity documents | Object detection; does not need OCR to propose the visual box |
| BlazeFace / Haar | Image regions to face boxes | Face or portrait anonymization | Visual detector; separate from text recognition |
| OpenCV QR detector | Image regions to QR boxes | QR codes, including inverted/dark-mode variants | Locates visual codes without needing their contents as OCR text |

LayoutLMv3 uses three aligned inputs: token IDs, each token’s bounding box normalized to integer coordinates from 0 to 1000, and a 224 × 224 RGB image. Its classifier predicts BIO labels (`B-` beginning, `I-` inside, `O` outside) for `PERSON`, `ADDRESS`, `ORG`, and `SECRET`. It is useful when meaning depends on both text and page layout—for example, an unlabeled multi-line address or a value separated from its column heading.

YOLO26 detects regions directly in image space. The reported seven target classes are `PERSON_NAME`, `ID_NUMBER`, `DOB`, `ADDRESS`, `PHOTO`, `SIGNATURE`, and `PASSPORT_MRZ`. It is especially useful for non-text regions, such as a portrait or signature, and fields that are hard to read because of glare or stylized printing.

### Masking, verification, and privacy

- **Masking is pixel replacement, not detection.** Detection proposes regions; masking overwrites the underlying pixels. Text can use a solid black box or a solid placeholder badge. Face regions use pixelation and strong blur.
- **Why not blur text?** Text blur can leave information recoverable. The project’s constraint is to keep text masking opaque and irreversible.
- **Zero-Leak Verification:** the default fast path re-scans padded, merged crops around redacted text/QR regions with grayscale OCR and rule detectors. `--strict-verify` selects a full-image re-scan instead. If residuals are detected, the pipeline attempts a padded remediation and checks again.
- **Be precise when describing the guarantee:** a passing result means the configured re-scan detectors found no residuals; it does not prove that no unknown or undetected PII exists. Human preview remains important, especially for poor-quality or unfamiliar images.
- **Privacy by design:** inference runs locally; audit output is intended to contain counts, categories, timings, and pass status—not detected raw text.

## 4. Training notebooks and results

### LayoutLMv3 fine-tuning notebook

The self-contained Colab notebook trains `microsoft/layoutlmv3-base` and exports a CPU-usable INT8 ONNX bundle.

- **Data:** 2,000 training samples (1,000 synthetic + 1,000 rendered from `ai4privacy/pii-masking-300k`), 350 validation samples (200 synthetic + 150 rendered), and 200 synthetic holdout samples. Synthetic entity pools are disjoint between splits. The separate end-to-end benchmark uses another synthetic pool.
- **Training:** Tesla T4, 4 epochs, batch size 8, learning rate `3e-5`, max sequence length 512, seed 42; the recorded run took about 664 seconds.
- **Evaluation:** `seqeval` entity-level precision, recall, and F1 on a disjoint holdout; the validation set selects the best checkpoint. Do not mix validation scores with holdout scores.
- **Export:** ONNX opset 17, then dynamic INT8 quantization of `MatMul`/`Gemm` weights. The model bundle runs with ONNX Runtime and the Rust `tokenizers` package; PyTorch and Transformers are training-time tools, not runtime requirements.
- **Recorded holdout results:** untrained head F1 `0.0151`; fine-tuned PyTorch F1 `0.9971`; INT8 ONNX precision `0.9688`, recall `0.9813`, F1 `0.9750`. INT8 size is `235.68 MB` versus `478.48 MB` FP32 (about 2.03× smaller), with `98.55%` token-level argmax agreement.

The holdout is disjoint from training entities but is still a small synthetic-render evaluation, not proof of the same accuracy on every real-world ID, language, device, or layout.

### YOLO26 ID-field notebook

The notebook merges annotated identity-document datasets into a shared seven-class schema, trains `yolo26n.pt`, evaluates a holdout split, exports NMS-free ONNX, and checks runtime parity. The recorded local metrics bundle reports a Tesla T4 run of 35 epochs, batch size 16, 640-pixel input, and confidence threshold 0.30; its split counts are 2,297 train, 1,119 validation, and 746 test images.

- **Reported fine-tuned holdout:** precision `0.7529`, recall `0.7014`, mAP@50 `0.6428`, and mAP@50–95 `0.4519`. Strong reported classes include PHOTO (mAP@50 `0.8889`) and SIGNATURE (`0.8070`); DOB (`0.3299`) and ADDRESS (`0.4294`) are weaker.
- **Recorded bundle metadata:** output shape `[1, 1000, 6]`, with each row representing `[x1, y1, x2, y2, confidence, class_id]`; model size `9.45 MB`; mean PyTorch/ONNX IoU `1.0`; CPU ONNX latency `77.15 ms/image`.
- **Important source mismatch:** the current YOLO notebook’s export comment and assertion expect `[1, 300, 6]`, but the local `metrics.json` and `labels.json` report `[1, 1000, 6]`. Runtime decoding accepts `(1, N, 6)`, so it handles either row count, but the notebook and recorded bundle metadata should be reconciled before claiming a single export shape. For a viva, explain the six columns and report the bundle metadata as recorded, while being candid about the mismatch.
- **Baseline caveat:** the notebook’s zero-shot baseline computes its `map50` value as a precision × recall proxy, while the fine-tuned result uses YOLO validation mAP. Therefore, the reported baseline-to-fine-tuned change is useful context but is not a strictly apples-to-apples mAP comparison.

### End-to-end screenshot benchmark (different from model holdout)

The recorded benchmark covers eight disjoint synthetic screenshots. `fast` uses rules, label-neighbor, faces, and QR; `full` adds LayoutLMv3 when the local model bundle is available. The report records:

| Metric | Fast | Full |
|---|---:|---:|
| Precision / Recall / F1 | 0.9200 / 0.5476 / 0.6866 | 0.8810 / 0.8810 / 0.8810 |
| Ground-truth pixel coverage | 54.76% | 85.71% |
| Zero-leak verifier pass rate | 100% | 100% |
| p50 latency | 5.53 s | 10.04 s |

Explain the tradeoff: `full` substantially improves recall and pixel coverage on this benchmark, but has lower precision and higher latency. The verifier’s pass rate is not the same metric as detector recall: it says the verifier did not find residuals on these outputs, not that every possible real-world PII item is guaranteed to be found. These eight-image benchmark scores are not interchangeable with LayoutLMv3 token/entity F1 or YOLO box mAP.

## 5. Viva questions worth rehearsing

1. **Why is this computer vision rather than only NLP?** It processes image pixels, coordinate geometry, orientation, visual fields, faces, QR codes, and masks; text models are only one part.
2. **Why combine OCR, rules, LayoutLMv3, and YOLO?** OCR reads text, rules validate known formats, LayoutLMv3 uses text and layout context, and YOLO detects visual fields that may not be readable as text.
3. **What is the difference between classification, token classification, and object detection here?** LayoutLMv3 assigns BIO labels to tokens; YOLO predicts class-labelled boxes; a whole-image classifier would output a label for the image rather than localized regions.
4. **Why letterbox instead of stretch?** Letterboxing preserves aspect ratio, avoiding distorted field shapes; padding and scale must later be removed to return boxes to original pixels.
5. **What is mAP@50?** Mean average precision for detections using an IoU threshold of 0.50; it measures box localization and class ranking, not token labels or end-to-end redaction quality.
6. **What do precision and recall mean for redaction?** Precision describes how many flagged regions are truly sensitive; recall describes how many sensitive regions were found. High recall reduces missed PII; false positives can hide harmless content.
7. **Does a 100% verifier pass rate prove zero leaks?** No. It means this verifier found no residuals in those evaluated outputs. Shared detector blind spots, poor OCR, or unrecognized PII can remain.
8. **Why quantize LayoutLMv3?** To reduce model size and support CPU ONNX inference, accepting a small measured reduction from the FP32/PyTorch holdout score.
9. **What are the honest limitations?** Tiny/blurry text, glare/occlusion, non-Latin or out-of-domain documents, finite sequence length, CPU latency, synthetic-data domain shift, and imperfect detector recall.
10. **How do you protect privacy?** Process locally without runtime network calls; keep raw detected text out of audit records; overwrite text pixels opaquely; verify and preview the sanitized output.

## 6. What to study first today

1. Memorize the 60-second explanation and pipeline order.
2. Be able to sketch the image-to-mask coordinate path, including resize tracking and YOLO letterbox/unletterbox.
3. Explain OCR versus LayoutLMv3 versus YOLO using one example for each.
4. Learn the two different training setups and keep their metrics separate: LayoutLMv3 entity F1; YOLO box mAP/recall; screenshot pipeline F1/coverage.
5. Practice the precision/recall tradeoff, verifier caveat, offline privacy design, and honest limitations.
6. Be ready to disclose the `[1, 300, 6]` notebook versus `[1, 1000, 6]` recorded metadata discrepancy rather than silently choosing one.

For a presentation, the latest handover identifies the interactive deck, viva Q&A, and six curated validation examples as the live-demo materials. Treat those examples as a demonstration set, not as a substitute for the separate holdout metrics.

## Source files consulted

- `ai/HANDOVER.md`, `ai/CONSTRAINTS.md`, `ai/ARCHITECTURE.md`, `ai/ROADMAP.md`
- `docs/MODEL_TRAINING_REPORT.md`, `docs/TECHNOLOGY_STACK.md`, `docs/VIVA_QUESTIONS_AND_ANSWERS.md`, `docs/PRESENTATION_SCRIPT.md`
- `docs/artifacts/metrics.json`, `docs/artifacts/benchmark_results.json`
- `training/colab_finetune_layoutlmv3.ipynb`, `training/colab_finetune_yolo26_id.ipynb`
- `models/id_field_yolo26/metrics.json`, `models/id_field_yolo26/labels.json`
- `src/pii_redactor/prep.py`, `src/pii_redactor/detectors/vision_fields.py`, `src/pii_redactor/pipeline.py`, `src/pii_redactor/verifier.py`
