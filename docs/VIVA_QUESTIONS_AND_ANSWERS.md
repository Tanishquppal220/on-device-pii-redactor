# On-Device Visual PII & Credential Redactor — Viva Questions & Answers Guide

A structured viva defense reference covering **computer vision preprocessing, oriented OCR & virtual-upright geometry, deterministic checksums & `.env` sub-word slicing, `LayoutLMv3` INT8 ONNX, `YOLO26n` NMS-free ID detection, irreversible masking, zero-leak verification, and honest tradeoffs**—every answer mapped directly to the live codebase.

---

## 1. Project Concept, Privacy Gate & CV Framing

### Q1. What problem does this project solve, and why isn't text-only regex or a cloud API enough?
**30-Second Answer:**  
Developers, support staff, and AI browser agents routinely upload screenshots of IDs, KYC portals, bank tables, `.env` files, and QR codes to cloud LLMs. Text-only regex/NER cannot detect human faces, QR codes, rotated phone photos, or icon-only password fields (`[*] xK9#...`). Sending an unredacted image to a cloud redaction API leaks the secret *before* redaction. Our tool places a **100% offline, on-device privacy gate** between image capture and upload.

**Deep Technical Defense:**
- **4 Failure Modes Solved:**
  1. *Blind to pixels:* Regex/spaCy cannot see avatars, ID portraits, signatures, or payment QR codes.
  2. *Cloud-first paradox:* Cloud redactors require uploading raw PII off the user's machine.
  3. *Reversible blur:* Gaussian blur on crisp UI fonts can be deblurred or guessed by character-width fitting.
  4. *Context destruction:* Blacking out an entire `KEY=VALUE` token hides the variable name (`GITHUB_CLIENT_SECRET=`), breaking debugging workflows.
- **Code References:** `src/pii_redactor/pipeline.py` (`RedactionPipeline`), `ai/CONSTRAINTS.md`.

---

### Q2. Why is this a Computer Vision (CV) project rather than "just regex + NLP"?
**30-Second Answer:**  
Every stage from input normalization to verification depends on pixel-level computer vision and 2D spatial geometry: EXIF/alpha flattening, conditional bicubic upscaling, dark-mode `LAB`-space `CLAHE` enhancement, oriented 4-corner OCR polygons, virtual-upright $-\theta$ coordinate projection, `LayoutLMv3` `224x224` visual patch embeddings, `YOLO26n` object detection, BlazeFace/Haar face detection, multi-QR scanning, and irreversible pixel masking/verification.

**Code References:** `src/pii_redactor/prep.py`, `src/pii_redactor/ocr/line_builder.py`, `src/pii_redactor/detectors/vision_fields.py`, `src/pii_redactor/masking.py`.

---

### Q3. How do you guarantee that the pipeline itself never leaks raw PII into logs, crash traces, or JSON outputs?
**Answer:**  
Enforced structurally in `src/pii_redactor/models.py` using Pydantic v2 (`frozen=True`, `extra="forbid"`):
1. `WordBox.text`, `WordBox.polygon`, `TextLine.text`, and `TextLine.words` use `Field(repr=False)` with custom `__repr__()` / `__str__()` returning only character length and geometry (`WordBox(len=12, box=..., confidence=0.98)`), preventing accidental leaks in stack traces or `pytest` failures.
2. `Detection` and `RedactionAuditLog` have **no `text` field at all** and `extra="forbid"` rejects any attempt to attach raw strings. They emit only `category`, `method`, `box`, `confidence`, `counts`, `timings_ms`, `zero_leak_passed`, and `residual_leaks_count`.

---

## 2. Layer 0 & Layer 1 — Image Prep, OCR & Geometric Line Reconstruction

### Q4. Why does `prep.py` conditionally upscale small images and use conservative outer rounding (`from_unscaled`)?
**Answer:**  
Small 10–12px terminal or UI fonts suffer OCR character drops. `load_and_prepare()` (`src/pii_redactor/prep.py`) rejects images above `MAX_IMAGE_PIXELS = 40_000_000` (decompression-bomb guard), applies `ImageOps.exif_transpose()`, composites transparent PNGs onto opaque white `(255, 255, 255, 255)`, and applies `cv2.INTER_CUBIC` upscaling (up to `2.0x`, capped at `2800px` long edge) when `orig_width < 1400` or `min(orig_width, orig_height) < 1200`.

When mapping OCR-space boxes back to original image pixels, standard `round()` can leave a 1-pixel edge of a digit unmasked. `BoundingBox.from_unscaled()` (`src/pii_redactor/models.py`) uses **conservative outer rounding**: `floor` on top-left `(x, y)` and `ceil` on bottom-right `(x + w, y + h)`.

---

### Q5. How do you handle dark-mode screenshots (IDEs, `.env` editors, dark bank UIs)?
**Answer:**  
`prep.py` computes grayscale `median_luma`. When `median_luma < 90.0` (`DARK_MODE_LUMA_THRESHOLD`), it marks `is_dark_mode = True`, inverts RGB (`cv2.bitwise_not`), converts to `LAB` color space, and applies **CLAHE** (`clipLimit=2.0`, `tileGridSize=(8, 8)`) strictly on the `L` luminance channel to produce `dark_variant_rgb`.

In `RapidOCRBackend` (`src/pii_redactor/ocr/rapidocr_backend.py`), `extract_with_dark_fallback()` runs OCR on both `ocr_rgb` and `dark_variant_rgb`, then merges boxes via `deduplicate_word_boxes()` (`iou >= 0.5` or `containment >= 0.85`). Similarly, `detect_qr_codes()` (`src/pii_redactor/detectors/qr.py`) scans both normal grayscale and inverted grayscale so white-on-dark QR codes are decoded.

---

### Q6. Why does naive `y`-sorting fail on tilted phone photos, and how does `build_lines()` fix it without rotating the image?
**Answer:**  
On a tilted photo (e.g., 25° or 90°), two words on the same physical line have different `y` coordinates, while unrelated columns can share a `y` coordinate. `build_lines()` (`src/pii_redactor/ocr/line_builder.py`) avoids blurry raster rotation during line reconstruction:
1. **Circular Angle Bucketing (`group_words_by_orientation`):** Computes each word's baseline angle $\theta = \text{atan2}(\Delta y, \Delta x)$ weighted by edge length and clusters words within `15.0°` using weighted circular mean.
2. **Virtual-Upright Projection (`to_virtual_rect`):** Rotates word polygon vertices mathematically by $-\theta$:
   $$x' = x \cos\theta + y \sin\theta, \qquad y' = -x \sin\theta + y \cos\theta$$
3. **Row Overlap & Column-Gap Splitting:** Groups words whose vertical overlap ratio in $y'$ is $\ge 0.5$, sorts left-to-right in $x'$, and splits into separate `TextLine` objects whenever horizontal gap exceeds `max(24.0, 2.0 * median_height)`—keeping multi-column tables cleanly separated.

---

### Q7. What caused dark-mode `.env` backwards slicing earlier, and how did you fix it?
**Answer:**  
When `RapidOCR` runs on high-contrast/upscaled crops, its `text_cls` angle classifier can occasionally misclassify an upright crop as `180°`, reversing `char_polygons` order so sub-word value slicing masked the key name instead of the secret value! We fixed this in `ocr/rapidocr_backend.py` and `ocr/base.py` by raising `cls_upside_down_threshold = 0.92`, applying upright majority consensus across line crops, and canonicalizing the reading basis `[BR, BL, TL, TR]`.

---

## 3. Layer 2 — Deterministic Math, Checksums & `.env` Slicing

### Q8. Explain the Verhoeff checksum for Aadhaar and why it beats simple mod-10 sums.
**Answer:**  
Implemented in `src/pii_redactor/detectors/checksums.py`, Indian Aadhaar numbers are 12 digits starting with `2–9` (with >1 unique digit) validated using the **Verhoeff** check digit over the non-commutative dihedral group $D_5$ (`_VERHOEFF_D`, `_VERHOEFF_P`, `_VERHOEFF_INV`). Iterating right-to-left:
$$c_0 = 0, \qquad c_{i+1} = D[c_i,\; P[i \bmod 8][d_i]], \quad \text{valid iff } c_{12} = 0$$
Unlike mod-10 sums, Verhoeff catches **100% of single-digit errors** and **100% of adjacent transposition errors** (e.g., `49` $\leftrightarrow$ `94`), eliminating random 12-digit false positives like phone/order numbers.

---

### Q9. How do you handle OCR digit confusion (`O`/`0`, `I`/`1`, `S`/`5`) without falsely turning English words into card numbers?
**Answer:**  
`try_normalize_digits(raw, min_digit_ratio=0.80)` (`src/pii_redactor/detectors/checksums.py`) substitutes `_OCR_DIGIT_MAP` (`O/o -> 0`, `I/l/| -> 1`, `S/s -> 5`, `B -> 8`, `Z/z -> 2`) **only** when at least `80%` of characters are genuine ASCII digits `0–9`. Thus a word like `"BOSSLESS"` fails the digit-ratio gate immediately, while `"4532 1111 2222 333B"` is normalized and caught. Additionally, Luhn-valid 13–19 digit numbers must pass at least one card guard (`_has_card_grouping`, `is_valid_card_iin`, or `_has_card_context`) so 14–16 digit timestamps or order IDs are not misflagged.

---

### Q10. How does Shannon entropy detect unknown API keys without flagging normal English words or URLs?
**Answer:**  
`shannon_entropy()` (`src/pii_redactor/detectors/patterns.py`) computes:
$$H(X) = -\sum_{c \in \Sigma} \frac{\text{count}(c)}{N} \log_2 \left(\frac{\text{count}(c)}{N}\right)$$
Generic high-entropy tokens require `len >= 20` (relaxed to `>= 12` for `=`-assigned `.env` values), mixed alphabetic + numeric characters, exclusion of URLs (`://`), file paths, UUIDs, and template placeholders (`<YOUR_KEY>`, `${VAR}`, `localhost`), and `H(X) >= 3.7` bits/char.

---

### Q11. How do you mask a `.env` secret like `GITHUB_CLIENT_SECRET=ghp_9xK2...` while keeping `GITHUB_CLIENT_SECRET=` readable?
**Answer:**  
When OCR emits `GITHUB_CLIENT_SECRET=ghp_9xK2...` as one `WordBox`, `detectors/label_neighbor.py` (`_GLUED_SECRET_RE` + `_classify_key` matching suffixes like `_SECRET`, `_KEY`, `_TOKEN`, `_PASSWORD`, `_DSN`) and `detectors/patterns.py` (`_emit_detection`) isolate the character range `[val_start : val_end]` strictly after `=` or `:`. Then `slice_word_geometry()` (`detectors/base.py`) slices exact `char_polygons[start:end]` (or projects the oriented word polygon onto reading basis $(\hat{u}, \hat{v})$ proportionally), generating a tight polygon around **only the secret value**. Similarly, `_URL_CREDS_RE` (`env_url_creds`) masks only the password between `:` and `@` in `postgres://user:pass@host`.

---

## 4. Layer 3 — `LayoutLMv3` INT8 ONNX & `YOLO26n` Visual ID Detection

### Q12. Why fine-tune `LayoutLMv3` instead of using spaCy / Presidio alone?
**Answer:**  
Pure 1D text NER (`Presidio` + `en_core_web_sm`) fails on screenshots with unlabeled multi-line addresses, columnar bank tables (header far above value), icon-only password fields, and Indian names/addresses. `microsoft/layoutlmv3-base` attends jointly over **text BPE tokens**, **2D layout boxes normalized to `[0..1000]`**, and **`224x224` RGB visual patches**.

On our strictly disjoint `200`-image `test_holdout` set (`docs/artifacts/metrics.json`):
- Untrained head F1: **`0.0151`**
- Fine-tuned PyTorch F1: **`0.9971`**
- Exported INT8 ONNX F1: **`0.9750`** (`235.68 MB`, `2.03x` smaller than `478.48 MB` FP32, `98.55%` token parity, running purely on `onnxruntime` + Rust `tokenizers` without `torch` or `transformers`).

And on the end-to-end `T-011` screenshot benchmark (`docs/artifacts/benchmark_results.json`), enabling `LayoutLMv3` (`full` vs `fast`) boosts overall F1 from **`0.6866` → `0.8810`** and true pixel redaction rate from **`54.76%` → `85.71%`**.

---

### Q13. Why add `YOLO26n` on top of `LayoutLMv3` and OCR?
**Answer:**  
Photographed physical Government IDs (Aadhaar, PAN, Driving License, Passport) have glare, holograms, stamps, curved fonts, and non-text fields like **signatures** and **ID portrait photos** where OCR can drop characters. Our Colab-trained `yolo26n.pt` model (exported to `models/id_field_yolo26/model.onnx`, `9.45 MB`, `~77.15 ms` CPU/image) outputs **end-to-end NMS-free `[1, 1000, 6]`** detections (`[x1, y1, x2, y2, conf, class_id]`) across `PERSON_NAME`, `ID_NUMBER`, `DOB`, `ADDRESS`, `PHOTO`, `SIGNATURE`, and `PASSPORT_MRZ`.
- Baseline zero-shot `mAP@50`: `0.0099` (Recall `0.075`)
- Fine-tuned holdout `mAP@50`: **`0.6428`** (Recall **`0.7014`**, Precision **`0.7529`**; `PHOTO` `0.8889`, `SIGNATURE` `0.8070`, `PERSON_NAME` `0.7258`, `ID_NUMBER` `0.6755`).
- `YOLO26IDDetector` (`src/pii_redactor/detectors/vision_fields.py`) performs aspect-preserving `640x640` letterboxing (`(114, 114, 114)` pad) and `unletterbox_box()` back to original pixel coordinates with **zero `ultralytics` or `torch` runtime imports**.

---

### Q14. How do cross-layer deduplication and modality separation (`L-PL2`) work in `pipeline.py`?
**Answer:**  
`_deduplicate_detections()` sorts all detections descending by `(_METHOD_PRIORITY, confidence)` (`api_key_prefix=100` > `verhoeff=95` > `luhn=90` > `pan_regex=85` > ... > `yolo26_id_onnx=55` > `layoutlmv3_onnx=50` > `opencv_qr=40` > `blazeface=35`). Crucially, visual categories (`FACE`, `QR_CODE`) and text categories **never** suppress each other (`cand_is_visual != ex_is_visual`), so a face photo overlapping an address line keeps both redactions intact.

---

## 5. Layer 4 — Irreversible Masking, Zero-Leak Verification & Latency Optimization

### Q15. How do Placeholder `<TAG>` badges remain 100% irreversible while keeping screenshots readable?
**Answer:**  
In `src/pii_redactor/masking.py`:
- **Text & QR (`RedactionStyle.PLACEHOLDER`, default):** Computes basis-aligned dynamic padding (`4–16px`), fills the entire polygon solidly with deep slate `(24, 28, 36)` (overwriting 100% of underlying RGB pixels—never semi-transparent or blurred!), draws a subtle `(71, 85, 105)` border, and renders centered `<CATEGORY>` text (`<AADHAAR>`, `<API_KEY>`, `<PASSWORD>`). For tilted polygons (`|uy| >= 0.06`), the badge is rendered into a `(u_len, v_len)` buffer and warped inside `local_mask > 0`. `RedactionStyle.BLACK_BOX` (`--style black`) fills solid `(0, 0, 0)`.
- **Faces (`_apply_face_anonymization`):** Expands box by `12%`, downsamples ROI to `6x6` blocks (`INTER_AREA`), upsamples (`INTER_NEAREST`), and applies heavy odd-kernel Gaussian blur inside the polygon.

---

### Q16. Why did dark-mode `.env` screenshots previously hit ~32s latency, and how did `verify_cropped_regions` solve it?
**Answer:**  
Previously, `verify_zero_leak()` ran a **full-image** re-scan (dual-pass dark-mode OCR + full `LayoutLMv3`), roughly doubling total runtime (for example, in `docs/artifacts/showcase_audit.json`, `ocr=4,906.79 ms` and `verification=4,615.02 ms`; on larger dark-mode `.env` screenshots, 4–6 full OCR passes + 2–3 transformer passes reached `~32s`).

Now, `verify_cropped_regions()` (`src/pii_redactor/verifier.py`, default `fast_verify=True`) pads and merges detected regions (`crop_padding_px=40`, `merge_gap_px=48`), runs **single-pass grayscale OCR** only on those small ROIs, filters out our own `<TAG>` placeholder text (`_filter_placeholder_residuals` so badges never cause infinite remediation loops), and still supports `--strict-verify` for full-image re-scanning when needed. If any residual leak appears, `pipeline.py` performs one `10px`-padded remediation pass and re-verifies (`zero_leak_passed=False` exits CLI with code `1`).

---

## 6. Viva Honest Limitations & Follow-Up Defenses

### Q17. Why does CPU execution take ~5–10 seconds on some images instead of 50 ms?
**Answer:**  
Running RapidOCR + dark-mode fallback + `235.68 MB` `LayoutLMv3` INT8 ONNX + `YOLO26n` ONNX + BlazeFace/QR + Zero-Leak verification on CPU trades latency for **100% offline privacy and multi-modal recall**. Measured on `T-011` (`docs/artifacts/benchmark_results.json`): `fast` mode runs at **`~5.53 s` p50** (`0.6866` F1), `full` mode runs at **`~10.04 s` p50** (`0.8810` F1), and `YOLO26n` ONNX adds only **`~77.15 ms`** per image. Future optimization paths include GPU/CoreML/DirectML ONNX execution providers or input-resolution policies.

### Q18. What are the honest limitations of the current system?
**Answer:**
1. **Tiny/Degraded Text (`< 8px`):** Extreme downscaled thumbnails or heavy motion blur can still drop OCR characters even after `2x` bicubic upscaling.
2. **Language Scope:** `RapidOCR` defaults, `LayoutLMv3-base`, and `en_core_web_sm` are optimized for English/Latin UIs and Indian ID formats (`Aadhaar`, `PAN`).
3. **Chunk Boundary Window (`510` tokens):** `LayoutLMv3Detector` processes sequential `510`-token chunks with word-boundary backoff.
4. **No `100%` Mathematical Guarantee:** Like any CV/ML system, severe glare, occlusion, or unusual layouts can reduce recall; that is why the Zero-Leak verification pass + human preview in Streamlit/CLI are integral to the workflow.
