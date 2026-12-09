# Complete Project Guide — On-Device Visual PII & Credential Redactor

> **Purpose of This Document:** This is the single master reference for understanding, studying, and presenting **every layer** of `on-device-pii-redactor` — the threat model, exact mathematics, data contracts, computer vision geometry, neural architectures, training metrics, known limitations, and implemented upgrades.
>
> **Visual Viva Companions:** Open [`docs/viva_presentation.html`](viva_presentation.html) (16-slide interactive deck with SVGs, Fullscreen `F`, Notes `N`, Grid `G`), [`docs/viva_guide.html`](viva_guide.html) (interactive visual stage explorer & Q&A flashcards), [`docs/VIVA_QUESTIONS_AND_ANSWERS.md`](VIVA_QUESTIONS_AND_ANSWERS.md), and [`docs/PRESENTATION_SCRIPT.md`](PRESENTATION_SCRIPT.md).

---

## Table of Contents

1. [Problem Statement & Privacy Threat Model](#1-problem-statement--privacy-threat-model)
2. [End-to-End Architecture & Data Flow](#2-end-to-end-architecture--data-flow)
3. [Typed Data Contracts & Security Invariants (`models.py`)](#3-typed-data-contracts--security-invariants-modelspy)
4. [Layer 0: Image Preparation & Coordinate Mapping (`prep.py`)](#4-layer-0-image-preparation--coordinate-mapping-preppy)
5. [Layer 1: Pluggable OCR, Oriented Polygons & Virtual-Upright Line Builder (`ocr/`)](#5-layer-1-pluggable-ocr-oriented-polygons--virtual-upright-line-builder-ocr)
6. [Layer 2A: Deterministic Math, Checksums & Pattern Rules (`detectors/checksums.py`, `patterns.py`)](#6-layer-2a-deterministic-math-checksums--pattern-rules)
7. [Layer 2B: Spatial Label-Neighbor & `.env` Value Slicing (`detectors/label_neighbor.py`, `base.py`)](#7-layer-2b-spatial-label-neighbor--env-value-slicing)
8. [Layer 3: Multimodal `LayoutLMv3` INT8 ONNX, Presidio, BlazeFace, Multi-QR & `YOLO26` (`detectors/`)](#8-layer-3-multimodal-layoutlmv3-int8-onnx-presidio-blazeface-multi-qr--yolo26)
9. [Layer 4: Cross-Layer Deduplication, Irreversible Masking & Zero-Leak Verification](#9-layer-4-cross-layer-deduplication-irreversible-masking--zero-leak-verification)
10. [Why `.env` Dark-Mode Screenshots Previously Hit Misses & 32s Latency (and How We Fixed It)](#10-why-env-dark-mode-screenshots-previously-hit-misses--32s-latency)
11. [CLI, Python API, Streamlit UI & Benchmark Suite](#11-cli-python-api-streamlit-ui--benchmark-suite)
12. [Known Limitations & Future Roadmap](#12-known-limitations--future-roadmap)

---

## 1. Problem Statement & Privacy Threat Model

When developers, support engineers, or AI browser agents share screenshots with cloud LLMs (ChatGPT, Claude, Gemini) or upload bug reports, screenshots routinely expose:
- **National IDs & Financial Numbers:** 12-digit Indian Aadhaar numbers, 10-character PANs, 13–19 digit Credit/Debit cards.
- **Developer Credentials:** `.env` files, terminal dumps, API keys (`sk_live_...`, `ghp_...`, `AIza...`, `AKIA...`), JWTs, database DSNs, passwords, PINs, and CVVs.
- **Unstructured PII:** Full names, multi-line residential addresses, and employer/organization names in KYC portals, tables, and chat logs.
- **Visual Biometrics & Machine-Readable Codes:** Human faces (avatars, KYC selfies, ID photos) and QR codes (UPI payment handles, Aadhaar e-KYC QR, 2FA TOTP seeds).

### Why Naive Solutions Fail
1. **Text-only regex/NER cannot see pixels:** Faces, QR codes, rotated phone photos, and icon-only password fields (`[*] xK9#mP2qL8vR`) have no plain-text label.
2. **Cloud vision APIs defeat the purpose:** Sending a sensitive screenshot to a remote API to redact it leaks the unredacted image first.
3. **Blurring text is insecure:** Gaussian blur on crisp UI fonts can often be reversed or guessed via character-width fitting.
4. **Full black holes hurt AI utility:** Masking an entire `KEY=VALUE` token hides the key name (`GITHUB_CLIENT_SECRET=`) so a cloud coding assistant loses context about which variable is missing or misconfigured.

### Non-Negotiable Security Rules (`ai/CONSTRAINTS.md`)
- **Zero Outbound Network Calls at Runtime:** No cloud LLM SDKs, no Hugging Face Hub auto-downloads, no Streamlit telemetry (`gatherUsageStats = false`).
- **Zero Raw PII Persistence:** `WordBox` and `TextLine` suppress `text` via `Field(repr=False)` and custom `__repr__`. `Detection` and `RedactionAuditLog` structurally forbid raw strings (`extra="forbid"`).
- **Irreversible Pixel Destruction:** Text and QR regions overwrite underlying RGB pixels completely (either solid black `(0, 0, 0)` or opaque dark slate placeholder badges; never semi-transparent overlays or reversible text blur); faces undergo downscale-to-`6x6` pixelation + heavy odd-kernel Gaussian blur.

---

## 2. End-to-End Architecture & Data Flow

```mermaid
flowchart LR
    In["Input Image\n(Path / Bytes / RGB Array)"] --> Prep["Layer 0: prep.py\nEXIF + Alpha Flatten +\nConditional 2x Upscale +\nDark-Mode Check (Luma < 90)"]
    Prep --> OCR["Layer 1: OCRBackend\nRapidOCR (Primary) / Tesseract 5\n+ Dark Fallback Merge"]
    OCR --> Lines["ocr/line_builder.py\nCircular Angle Buckets +\nVirtual-Upright Clustering +\nCharSpan Mapping"]

    Lines --> L2A["Layer 2A: Patterns & Math\nVerhoeff, Luhn, PAN, Email,\nPhone, Prefixes, Entropy"]
    Lines --> L2B["Layer 2B: Label-Neighbor\nGlued KEY=VALUE Slicing +\nRight/Below Spatial Search"]
    Lines --> L3MM["Layer 3A: Multimodal AI\nLayoutLMv3 INT8 ONNX\n(or Presidio Baseline)"]
    Prep --> L3MM
    Prep --> L3Vis["Layer 3B: Visual Detectors\nBlazeFace / Haar + Multi-QR\n(+ YOLO26 ID ONNX)"]

    L2A --> Dedup["Layer 4: pipeline.py\nPriority Deduplication\n(Text vs Visual Separation)"]
    L2B --> Dedup
    L3MM --> Dedup
    L3Vis --> Dedup

    Dedup --> Mask["masking.py\nBasis-Padded Fill / Placeholder\n+ Face Pixelate & Blur"]
    Mask --> Verify["verifier.py\nZero-Leak Verification\n(+ 10px Remediation Pass)"]
    Verify --> Out["Output: Sanitized RGB\n+ Secret-Free RedactionAuditLog"]
```

### Execution Modes (`PipelineMode` in `pipeline.py`)

| Mode | Deterministic Rules + Neighbors | Visual (Faces + Multi-QR) | Multimodal / NER (`LayoutLMv3` / `Presidio`) | Best Use Case |
|---|---|---|---|---|
| `fast` | Yes | Yes | Disabled (`None`) | Low-latency credential/ID/card/QR filtering |
| `full` | Yes | Yes | **Required:** `LayoutLMv3Detector` (raises `ModelNotFoundError` if bundle missing) | Maximum recall on unstructured names, addresses, orgs, KYC cards |
| `auto` | Yes | Yes | Uses `LayoutLMv3Detector` if `models/pii_ner_onnx/` exists, else `PresidioBaselineDetector` if `en_core_web_sm` is installed locally, else `fast` | Default resilient runtime mode |

---

## 3. Typed Data Contracts & Security Invariants (`models.py`)

All cross-layer objects in `src/pii_redactor/models.py` are immutable (`frozen=True`, `extra="forbid"`):

1. **`DetectionType` (`StrEnum`):**
- **Core & Government ID categories:** `AADHAAR`, `PAN`, `CREDIT_CARD`, `EMAIL`, `PHONE`, `API_KEY`, `PASSWORD`, `CVV`, `PIN`, `DOB`, `SIGNATURE`, `DRIVING_LICENSE`, `PASSPORT`.
- **Unstructured & visual categories:** `PERSON`, `ADDRESS`, `ORG`, `FACE`, `QR_CODE`.
2. **`BoundingBox`:**
   - Strictly non-negative `(x, y)` and positive `(width, height)` in **original input image pixels**.
   - Provides `clamp()`, `pad()`, `to_normalized_1000()`, `from_polygon()`, and `from_unscaled()`.
3. **`WordBox` & `TextLine`:**
   - Hold `text` and `words` **strictly in memory** with `Field(repr=False)` and custom `__repr__()`/`__str__()` returning only character length and box geometry (`WordBox(len=12, box=..., confidence=0.98)`), preventing accidental secret dumps in Python stack traces or pytest failures.
   - Store optional 4-corner oriented `polygon` (`tuple[tuple[int, int], ...]`).
4. **`CharSpan`:**
   - Maps character slice `[start, end)` inside `TextLine.text` back to `word_index` in `TextLine.words`, validated via `@model_validator`.
5. **`Detection` & `RedactionAuditLog`:**
   - Contains **no `text` field at all** — only `category`, `method`, `box`, `confidence`, `polygon`, per-category `counts`, `StageTimingMs` (`prep`, `ocr`, `rules`, `multimodal`, `faces_qr`, `masking`, `verification`, `total`), `zero_leak_passed`, and `residual_leaks_count`.

---

## 4. Layer 0: Image Preparation & Coordinate Mapping (`prep.py`)

`load_and_prepare()` accepts a `Path | str`, raw `bytes`, or a `uint8` RGB/RGBA/grayscale NumPy array and returns a `PreparedImage`:

### Step 1: Safety Bounds & Normalization
- **Decompression Bomb Guard:** Rejects any image exceeding `MAX_IMAGE_PIXELS = 40_000_000` (`40 MP`).
- **EXIF Transpose:** Calls `ImageOps.exif_transpose()` so smartphone portraits rotated via EXIF metadata have upright pixels before coordinate grids are built.
- **Alpha Compositing:** Flattens `RGBA`, `LA`, or transparent palette (`P`) PNGs onto opaque white `(255, 255, 255, 255)` so dark text on transparent terminal screenshots remains legible.

### Step 2: Conditional Bicubic Upscaling
Small UI text (e.g., 10–12px terminal fonts) is frequently misread by OCR. `prep.py` upscales **only** when:
$$\text{orig\_width} < 1400 \quad \lor \quad \min(\text{orig\_width}, \text{orig\_height}) < 1200$$
and $\max(\text{orig\_width}, \text{orig\_height}) < 2800$.
- Computes `chosen_scale = min(target_scale=2.0, 2800 / long_edge)` and resizes using `cv2.INTER_CUBIC`.
- Records exact floating-point `scale_x = ocr_width / orig_width` and `scale_y = ocr_height / orig_height`.

### Step 3: Conservative Outer Rounding (`BoundingBox.from_unscaled`)
When mapping OCR-space box $(x, y, w, h)$ back to original pixels, standard `round()` could leave 1 pixel of a digit exposed outside the mask. Instead, `from_unscaled()` uses **conservative outer rounding**:
$$x_1 = \max\left(0, \left\lfloor \frac{x}{\text{scale}_x} \right\rfloor\right), \quad y_1 = \max\left(0, \left\lfloor \frac{y}{\text{scale}_y} \right\rfloor\right)$$
$$x_2 = \min\left(W, \left\lceil \frac{x + w}{\text{scale}_x} \right\rceil\right), \quad y_2 = \min\left(H, \left\lceil \frac{y + h}{\text{scale}_y} \right\rceil\right)$$

### Step 4: Dark-Mode Detection & CLAHE Variant
Computes grayscale `median_luma = float(np.median(gray))`. If `median_luma < 90.0` (`DARK_MODE_LUMA_THRESHOLD`):
1. Marks `is_dark_mode = True`.
2. Inverts RGB pixels (`cv2.bitwise_not`).
3. Converts to `LAB` color space and applies **CLAHE** (`clipLimit=2.0`, `tileGridSize=(8, 8)`) strictly on the `L` luminance channel, then converts back to RGB as `dark_variant_rgb`.

---

## 5. Layer 1: Pluggable OCR, Oriented Polygons & Virtual-Upright Line Builder (`ocr/`)

### 5.1 Pluggable `OCRBackend` (`ocr/base.py`, `rapidocr_backend.py`, `tesseract_backend.py`)
- **`RapidOCRBackend` (Default):** Runs `rapidocr_onnxruntime` (`min_confidence=0.35`, `return_word_box=True`). Remember RapidOCR expects BGR arrays (`cv2.COLOR_RGB2BGR`).
- **`TesseractBackend` (Optional/Benchmark):** Wraps `pytesseract.image_to_data(..., config="--psm 6", output_type=Output.DICT)`.
- **Dark-Mode Merge (`extract_with_dark_fallback`):** If `prepared.dark_variant_rgb` exists, runs OCR on both `ocr_rgb` and `dark_variant_rgb`, sorts candidates by `(confidence, is_primary)` descending, and suppresses duplicates where `box_iou >= 0.5` or `box_containment >= 0.85`.

### 5.2 Orthonormal Reading Basis & 180° Reversal Fix (`D-008`)
When a phone photo is rotated 45°, 90°, 135°, or 180°, `RapidOCR` can return phrase polygons and per-character `char_polygons` whose order is reversed for upside-down crops:
1. `_detect_upside_down_flags()` batch-queries `engine.text_cls(crops)`. If class is `"180"` with confidence $\ge 0.7$, `is_upside_down = True` and `char_polygons` are reversed before slicing words.
2. `_resolve_reading_basis()` computes the orthonormal reading basis $(\hat{u}, \hat{v})$ in image space from first-to-last character centroid (or longest polygon edge):
   $$\hat{u} = \frac{(dx, dy)}{\|(dx, dy)\|}, \qquad \hat{v} = (-u_y, u_x)$$
3. `split_phrase_into_words()` projects character polygon vertices onto $(\hat{u}, \hat{v})$ via dot products $u = p \cdot \hat{u}, v = p \cdot \hat{v}$, recovering tight 4-corner oriented quads `_uv_bounds_to_quad(u_min, u_max, v_min, v_max, basis)` (or proportional $(u_0, u_1)$ slices when exact `char_polygons` are unavailable).

### 5.3 Virtual-Upright Line Reconstruction (`ocr/line_builder.py`)
Axis-aligned `y`-sorting breaks completely when text is tilted (e.g., 45° or 90°). `build_lines()` solves this without rotating raster pixels:
1. **Orientation Bucketing (`group_words_by_orientation`):**
   - Computes each word's baseline angle $\theta = \text{atan2}(\Delta y, \Delta x)$ from its polygon top edge (snapping $|\theta| \le 2^\circ$ to $0^\circ$) weighted by edge length.
   - Clusters words whose circular angle difference $|\text{atan2}(\sin(a-b), \cos(a-b))|$ is within `15.0°`, updating bucket angle via weighted circular mean:
     $$\bar{\theta} = \text{atan2}\left(\sum w_i \sin \theta_i,\; \sum w_i \cos \theta_i\right)$$
2. **Virtual-Upright Projection (`to_virtual_rect`):**
   - Projects each word's polygon vertices by $-\theta$:
     $$x' = x \cos\theta + y \sin\theta, \qquad y' = -x \sin\theta + y \cos\theta$$
3. **Row Grouping & Column-Gap Splitting (`_cluster_orientation_bucket`):**
   - Groups words into rows when vertical overlap ratio $\frac{\min(y_{2a}, y_{2b}) - \max(y_{1a}, y_{1b})}{\min(h_a, h_b)} \ge 0.5$.
   - Sorts each row left-to-right in $x'$ and **splits across horizontal gaps** exceeding `gap_limit = max(24.0, 2.0 * median_height)` so two side-by-side table columns never merge into one fake `TextLine`!
   - Builds `TextLine` with exact `CharSpan(start, end, word_index)` entries linking every character back to its `WordBox`.

---

## 6. Layer 2A: Deterministic Math, Checksums & Pattern Rules

Deterministic detectors (`detectors/checksums.py`, `detectors/patterns.py`) execute in **< 1 ms** with near-zero false positives.

### 6.1 OCR Digit Lookalike Normalization (`_OCR_DIGIT_MAP`)
OCR engines frequently confuse visually similar characters in low-DPI UI fonts:
`O/o -> 0`, `I/l/| -> 1`, `S/s -> 5`, `B -> 8`, `Z/z -> 2`.
`try_normalize_digits(raw, min_digit_ratio=0.80)` strips spaces/hyphens, requires at least **80%** genuine ASCII digits (`0–9`) so regular English words like `"BOSSLESS"` are never mangled into fake card numbers, and substitutes only the remaining lookalikes.

### 6.2 Verhoeff Checksum (Aadhaar — Dihedral Group $D_5$)
Every valid 12-digit Aadhaar number starts with `2–9` (never `0` or `1`), has >1 unique digit, and satisfies the **Verhoeff** check digit over the non-commutative dihedral group $D_5$ (symmetries of a regular pentagon). Unlike simple mod-10 sums, Verhoeff catches **100% of single-digit errors** and **100% of adjacent transposition errors** (e.g., `49` $\leftrightarrow$ `94`).

- Uses three fixed lookup tables in `checksums.py`:
  - `_VERHOEFF_D[10][10]`: $D_5$ Cayley multiplication table
  - `_VERHOEFF_P[8][10]`: position-dependent permutation ($\pi^i \bmod 8$)
  - `_VERHOEFF_INV[10]`: multiplicative inverse in $D_5$
- **Validation Formula** (iterating digits from right to left, $i = 0 \dots 11$):
  $$c_0 = 0, \qquad c_{i+1} = D\Big[c_i,\; P[i \bmod 8][d_i]\Big]$$
  Valid iff $c_{12} = 0$.

### 6.3 Luhn Mod-10 Checksum + IIN/BIN & Context Guards (Payment Cards)
For 13–19 digit card candidates (normalized via `try_normalize_digits(..., min_digit_ratio=0.80)`):
1. **Luhn Algorithm (`luhn_validate`):** Iterates right-to-left ($i = 0 \dots n-1$); doubles every odd-indexed digit ($i \bmod 2 = 1$), subtracts `9` if $> 9$, and requires $\sum v_i \equiv 0 \pmod{10}$.
2. **False-Positive Guards (Prevents flagging 14–16 digit Order IDs/Timestamps):** A Luhn-valid number is flagged as `CREDIT_CARD` **only if** at least one holds:
   - `_has_card_grouping(raw)`: $\ge 3$ space/hyphen groups of 3–6 digits (e.g., `4532 1111 2222 3333`)
   - `is_valid_card_iin(norm)`: matches Visa (`4`, len 13/16/19), Amex (`34`/`37`, len 15), Mastercard (`51–55` or `2221–2720`, len 16), Discover/RuPay (`60`/`65`/`81`/`82` or `622126–622925`, len 16/19), or JCB (`3528–3589`, len $\ge 16$)
   - `_has_card_context(line.text)`: keyword match (`card`, `visa`, `mastercard`, `rupay`, `amex`, `debit`, `credit`, `cvv`, `exp`, `valid thru`).

### 6.4 Regex & Shannon Entropy Detectors (`patterns.py`)
Detected in strict priority order on each `TextLine` with span overlap exclusion (`_overlaps_claimed`):

| Priority | Category (`method`) | Rule / Guard | Confidence |
|---|---|---|---|
| 1 | `API_KEY` (`api_key_prefix`) | `Bearer <16+>` or known prefixes: `sk-(live-\|test-)?`, `sk_(live\|test)_`, `gh[pousr]_`, `github_pat_`, `AIza`, `(AKIA\|ASIA)`, `xox[baprs]-`, JWT `eyJ...` | `0.99` |
| 2 | `AADHAAR` (`verhoeff`) | 12 digits (`[2-9]` start) + 80% real digit ratio + `verhoeff_validate` | `0.99` |
| 3 | `CREDIT_CARD` (`luhn`) | 13–19 digits + `luhn_validate` + (grouping \| IIN \| card context) | `0.98` |
| 4 | `PAN` (`pan_regex`) | `[A-Z]{3}[ABCFGHLJPT][A-Z][0-9OISBZli\|]{4}[A-Z]` (official 4th-char entity code + 75% real digits in positions `5..9`) | `0.97` |
| 5 | `EMAIL` (`email_regex`) | Standard local@domain.tld match | `0.98` |
| 6 | `PHONE` (`phone_regex`) | Indian (`+91`/`0` + `[6-9]xxxxxxxxx`) & international `+CC ...` with `7 <= digits <= 15` | `0.94` |
| 7 | `API_KEY` (`high_entropy`) | Token `len >= 20`, mixed alpha + digit, not URL (`://` or `/`) or UUID, **Shannon entropy $\ge 3.7$ bits/char** | `0.88` |

**Shannon Entropy Formula (`shannon_entropy`):**
$$H(X) = -\sum_{c \in \Sigma} \frac{\text{count}(c)}{N} \log_2 \left(\frac{\text{count}(c)}{N}\right)$$
Random secret keys typically score $3.8\text{–}5.5$ bits/char, whereas repeated characters or English words score lower or fail the mixed alpha+digit check.

---

## 7. Layer 2B: Spatial Label-Neighbor & `.env` Sub-Word Value Slicing

`detectors/label_neighbor.py` and `detectors/base.py` detect **unstructured secrets** whose value format has no fixed checksum (passwords, PINs, CVVs, OTPs, `.env` keys, database URLs) while preserving variable/key names so downstream AI tools still know *which* field was masked:

### 7.1 Sub-Word Value Pixel Box Slicing (`detectors/base.py`)
When OCR reads `GITHUB_CLIENT_SECRET=ghp_abc123...` or `PIN:8492` as a single `WordBox`, masking the whole `WordBox` hides the key label. `slice_word_geometry(word, start, end)` and `geometry_for_char_range(line, start, end)` solve this cleanly:
1. **Exact Character Polygons (when attached):** Slices `word.char_polygons[start:end]` and computes tight $(u, v)$ bounds along `_word_reading_basis(word)` $= (\hat{u}, \hat{v})$.
2. **Oriented Polygon Proportional Slicing:** Projects `word.polygon` onto $(\hat{u}, \hat{v})$ and slices linearly by `start / len(word.text)` and `end / len(word.text)` along $\hat{u}$ while keeping $v_{\min}, v_{\max}$ intact, reconstructing a tight 4-corner polygon and `BoundingBox` (`_quad_and_box_from_uv`).
3. **Axis-Aligned Fallback:** Slices `word.box.x` proportionally across `[start:end]` so `box.x` starts strictly after `=` or `:`.

### 7.2 `.env` Key Suffixes, URL Credentials & Placeholder Exclusions (`label_neighbor.py` & `patterns.py`)
- **Expanded Glued Regex & Key Classifier (`_GLUED_SECRET_RE`, `_classify_key`):**
  - Supports variable keys up to 64 chars (`^[A-Za-z][A-Za-z0-9_.-]{0,63}\s*[:=]\s*(.+)$`).
  - Matches `_SINGLE_LABEL_MAP` plus suffix patterns `_ENV_SUFFIX_MAP` (`_PASSWORD`, `_PASS`, `_PWD`, `_PIN`, `_CVV`, `_SECRET`, `_KEY`, `_TOKEN`, `_DSN`, `_CREDENTIALS`, `_CREDENTIAL`) and substring patterns `_ENV_CONTAINS_MAP` (`CLIENT_SECRET`, `ACCESS_KEY`, `PRIVATE_KEY`, `AUTH_TOKEN`), case-insensitively.
  - Masks **strictly `[val_start : val_end]`** via `slice_word_geometry()`, keeping `GITHUB_CLIENT_SECRET=` or `STRIPE_API_KEY=` readable.
- **URL Password Masking (`_URL_CREDS_RE` $\rightarrow$ `env_url_creds`):**
  - For connection strings like `postgres://user:secretpass@host` or `redis://user:pass@host`, slices and masks **only the password** between `:` and `@`, never masking the protocol or public hostname (and `_EMAIL_RE` in `patterns.py` guards against misclassifying `user:pass@host` as an email).
- **Placeholder & Non-Secret Filtering (`_is_placeholder_value`, `_TEMPLATE_PLACEHOLDER_RE`):**
  - Ignores empty strings, `<YOUR_KEY>`, `${VAR}`, `{{VAR}}`, `[PLACEHOLDER]`, `changeme`, `null`, `true`, `false`, `localhost`, `127.0.0.1`, `0.0.0.0`, etc.
- **Pattern Slicing & Entropy Relaxation (`detectors/patterns.py`):**
  - `_emit_detection()` uses `geometry_for_char_range()` so `_BEARER_RE`, `_KNOWN_KEY_RE`, and generic tokens strip `KEY=`/`:` prefixes before computing box geometry (`API_KEY=ghp_...` masks only `ghp_...`).
  - `_is_generic_high_entropy_secret()` accepts `=`-assigned tokens down to `>= 12` chars and non-path `/` base64 tokens while still rejecting URLs (`://`), paths, UUIDs, and placeholders.
- **Spatial Neighbor Search (Two-Word & Single-Word Labels):**
  - Matches multi-word triggers (`API Key`, `Secret Key`, `Access Token`, `Client Secret`, `Master Password`, `UPI PIN`, etc.) or single triggers in orientation-bucketed virtual-upright space.
  - **Right Neighbor (`_find_right_neighbor`):** Same virtual row ($\ge 0.4$ overlap or center delta $\le 0.6 \max h$), horizontal distance $0 \le \Delta x \le \max(260, 14 \cdot h)$, collects up to 3 contiguous non-label tokens.
  - **Below Neighbor (`_find_below_neighbor`):** Vertical gap $-0.1 h \le \Delta y \le \max(45, 3.2 h)$ with horizontal overlap or left/center alignment; explicitly blocks rows matching `_ROW_FIELD_COLON_RE` (`\b[A-Za-z]{2,}\s*:|\b[A-Za-z][A-Za-z0-9_]{1,}\s*=\s*[^=\s]`) so a separate form field or `.env` line directly below never leaks into an empty field above.

---

## 8. Layer 3: Multimodal `LayoutLMv3` INT8 ONNX, Presidio, BlazeFace, Multi-QR & `YOLO26`

### 8.1 `LayoutLMv3Detector` (`detectors/multimodal.py`)
Runs `models/pii_ner_onnx/model.int8.onnx` (`235.68 MB`, trained on Tesla T4) strictly on CPU via `onnxruntime.InferenceSession(..., providers=["CPUExecutionProvider"])` + Rust `tokenizers.Tokenizer`:
1. **Rotation-Aware Preprocessing (`_rotate_image_and_boxes_to_upright`):**
   - If dominant angle $|\theta| > 3.0^\circ$, rotates `original_rgb` upright with `cv2.getRotationMatrix2D` + `cv2.warpAffine` and transforms all word polygons into `[0..1000]` upright coordinates so `LayoutLMv3`'s spatial embeddings align cleanly.
2. **Visual Patch Encoding (`_encode_pixel_values`):**
   - Resizes upright RGB to `224x224` (`BILINEAR`), divides by `255.0`, normalizes with `mean=(0.5, 0.5, 0.5)`, `std=(0.5, 0.5, 0.5)`, transposes to `(1, 3, 224, 224)` `float32`.
3. **Chunked Token Inference (`_predict_word_labels`):**
   - Pretokenizes `words` with `add_special_tokens=False`, sliding across chunks of `max_length - 2 = 510` tokens while backing off at word boundaries (`word_ids`) so subwords of a single word are never split across chunks.
   - Prepends `<s>` (`[CLS]`, box `(0,0,0,0)`) and appends `</s>` (`[SEP]`, box `(0,0,0,0)`), runs ONNX inference, applies softmax, and assigns the first subword's predicted BIO tag (`O`, `B/I-PERSON`, `B/I-ADDRESS`, `B/I-ORG`, `B/I-SECRET`) to each word.
4. **BIO Span Decoding (`_decode_bio_spans`):**
   - Groups consecutive `B-X`, `I-X` words, averages confidence (threshold `min_confidence = 0.5`), maps `SECRET -> DetectionType.PASSWORD`, and builds tight oriented polygons via `merge_word_geometry()`.

### 8.2 `PresidioBaselineDetector` (`detectors/ner.py`)
Used solely as a baseline or fallback in `auto` mode when `models/pii_ner_onnx/` is missing and `en_core_web_sm` is installed locally (`PERSON`, `LOCATION -> ADDRESS`, `ORGANIZATION/NRP -> ORG`). Never triggers runtime downloads (`NERModelUnavailableError`).

### 8.3 `AdaptiveFaceDetector` & OpenCV 5 Headless Safety (`detectors/faces.py`)
- Uses `BlazeFaceDetector` (MediaPipe Tasks `FaceDetector` with `models/blaze_face_short_range.tflite`, `min_confidence=0.5`) when present, otherwise falls back to `HaarCascadeFaceDetector` (`haarcascade_frontalface_default.xml`, `scaleFactor=1.1`, `minNeighbors=5`, `minSize=(24, 24)`).
- **OpenCV 5 Headless Compatibility Guard:** In `opencv-python-headless==5.1.0`, `cv2.CascadeClassifier` is absent (`hasattr(cv2, "CascadeClassifier") == False`). `_resolve_haar_cascade_path()` and `HaarCascadeFaceDetector.is_available()` safely check `getattr(cv2, "CascadeClassifier", None)` and `getattr(cv2, "data", None)` so `AdaptiveFaceDetector` degrades cleanly (`is_available() == False`, returning `[]`) rather than raising `AttributeError` when `.tflite` is absent (while still raising `FaceModelNotFoundError` if an explicit `cascade_path` is passed and missing).
- Rotates upright if $|\theta| > 3.0^\circ$, detects faces, maps bounding rectangles back to original coordinates via the inverse `2x3` affine matrix (`cv2.invertAffineTransform`), and deduplicates via NMS (`iou_thresh=0.45`).

### 8.4 Multi-QR Detector (`detectors/qr.py`)
Runs `cv2.QRCodeDetector().detectMulti()` on grayscale `original_rgb` **and** on `cv2.bitwise_not(gray)` whenever `prepared.is_dark_mode` is `True`, catching white-on-dark UPI, Aadhaar e-KYC, and 2FA QR codes (`iou_threshold=0.5` dedup).

### 8.5 `YOLO26` Government ID Visual Field Detector (`detectors/vision_fields.py`)
`YOLO26IDDetector` (`name = "yolo26_id_onnx"`) runs Ultralytics `YOLO26` exported to **native end-to-end NMS-free ONNX** (`[1, 300, 6]` output rows `[x1, y1, x2, y2, confidence, class_id]`) strictly on CPU via `onnxruntime` (zero `torch` or `ultralytics` runtime imports):
1. **Aspect-Preserving Letterbox (`letterbox_image`):** Computes `ratio = min(input_size / orig_w, input_size / orig_h)` (`input_size = 640`), resizes (`INTER_AREA` down / `INTER_LINEAR` up), pads symmetrically with Ultralytics gray `(114, 114, 114)` (`LETTERBOX_PAD_VALUE`), divides by `255.0`, and transposes to `(1, 3, 640, 640)` `float32` NCHW.
2. **Direct NMS-Free Decoding:** Filters rows with `conf >= conf_threshold` (default `0.30`) and finite values — no external NMS post-processing required.
3. **Exact Un-Letterboxing (`unletterbox_box`):** Maps predictions back to original image pixels:
   $$x_{\text{orig}} = \text{clamp}\left(\text{round}\left(\frac{x - \text{pad\_left}}{\text{scale}_x}\right),\, 0,\, W\right), \quad y_{\text{orig}} = \text{clamp}\left(\text{round}\left(\frac{y - \text{pad\_top}}{\text{scale}_y}\right),\, 0,\, H\right)$$
4. **Canonical Label Mapping (`map_label_to_detection_type`):** Maps `id_number`/`aadhaar` $\rightarrow$ `AADHAAR`, `pan` $\rightarrow$ `PAN`, `dl_no`/`driving_license` $\rightarrow$ `DRIVING_LICENSE`, `passport`/`mrz` $\rightarrow$ `PASSPORT`, `person_name` $\rightarrow$ `PERSON`, `dob` $\rightarrow$ `DOB`, `address` $\rightarrow$ `ADDRESS`, `photo`/`face` $\rightarrow$ `FACE`, `signature` $\rightarrow$ `SIGNATURE`, `qr` $\rightarrow$ `QR_CODE`.
5. **Pipeline Auto-Discovery (`pipeline.py`):** `RedactionPipeline.__init__` and `redact_image` accept `vision_model_dir: Path | str = Path("models/id_field_yolo26")`. Via `_resolve_vision_detector()`, when `vision_detector` is `None` and `mode != PipelineMode.FAST`, the pipeline automatically instantiates `YOLO26IDDetector(model_dir=Path(vision_model_dir))` whenever `is_available()` is `True` (and gracefully sets it to `None` when not yet extracted), prioritizing `"yolo26_id_onnx"` at `55` in `_METHOD_PRIORITY`. Passing an explicit missing path directly to `YOLO26IDDetector` still raises `VisionModelNotFoundError(FileNotFoundError)`.

---

## 9. Layer 4: Cross-Layer Deduplication, Irreversible Masking & Zero-Leak Verification

### 9.1 Priority Deduplication (`_deduplicate_detections` in `pipeline.py`)
Detections from all layers are sorted descending by `(_METHOD_PRIORITY, confidence)`:
- `api_key_prefix (100)` > `verhoeff (95)` > `luhn (90)` > `pan_regex (85)` > `email_regex (80)` > `phone_regex (75)` > `high_entropy (70)` > `label_neighbor_inline (65)` > `label_neighbor (60)` > `yolo26_id_onnx (55)` > `layoutlmv3_onnx (50)` > `presidio_spacy (45)` > `opencv_qr (40)` > `blazeface (35)` > `opencv_haar_face (30)`.
- **Modality Separation (`L-PL2`):** Visual detections (`FACE`, `QR_CODE`) and text detections **never** suppress each other (`cand_is_visual != ex_is_visual`), so a face photo overlapping an address on an ID card keeps both masks intact.

### 9.2 Irreversible Pixel Masking & Placeholder Badges (`masking.py`)
- **Faces (`_apply_face_anonymization`):** Expands box/polygon by `12%` (`max(4, round(0.12 * max_dim))`), downsamples ROI to `6x6` blocks (`INTER_AREA`), upsamples (`INTER_NEAREST`), applies heavy Gaussian blur (`k_dim = max(15, (min_dim // 2) | 1)`), and pastes cleanly inside the oriented polygon mask (`cv2.fillPoly`).
- **`RedactionStyle` (`PLACEHOLDER` default vs `BLACK_BOX`):**
  - Dynamic basis-aligned padding `pad_px = min(16, max(4, round(0.15 * min(w, h))))` (unless `text_padding_px` is overridden) expands oriented polygons along local $(\hat{u}, \hat{v})$ via `_pad_polygon()`.
  - **`RedactionStyle.BLACK_BOX` (`"black"`):** Fills the padded polygon/rectangle with solid black `(0, 0, 0)`.
  - **`RedactionStyle.PLACEHOLDER` (`"placeholder"`, new default):** Irreversibly overwrites 100% of underlying pixels with deep slate `(24, 28, 36)` (`_PLACEHOLDER_FILL`) + subtle `(71, 85, 105)` border (`_PLACEHOLDER_BORDER`), then renders centered `<CATEGORY>` text (`(226, 232, 240)`, e.g. `<AADHAAR>`, `<PASSWORD>`, `<API_KEY>`, `<PERSON>`, falling back to short aliases like `<ID>`, `<KEY>`, `<PWD>` if tight). For tilted polygons (`|uy| >= 0.06`), the badge is rendered into a `(u_len, v_len)` buffer and `cv2.warpAffine()`-clipped strictly inside `local_mask > 0` so underlying text is 100% overwritten without spilling outside the polygon.

### 9.3 Fast Cropped vs. Strict Full Zero-Leak Verification (`verifier.py`, `pipeline.py`)
- **Default Fast Cropped Verification (`verify_cropped_regions`, `fast_verify=True`):**
  - Pads and merges detected text/QR bounding boxes (`crop_padding_px=40`, `merge_gap_px=48` via `_merge_crop_boxes()`), runs **single-pass grayscale OCR** (`_prepare_fast_crop()`, skipping dual-pass dark inversion and skipping `LayoutLMv3`) on only those small crop ROIs, checks rules/label-neighbors/QR, and offsets residual detections back to full-image coordinates.
- **Placeholder Non-Looping Filter (`_filter_placeholder_residuals`):**
  - Recognizes bracketed/half-bracketed badge tokens (`_KNOWN_TAG_NAMES` like `<AADHAAR>`, `<PASSWORD>`, `<API_KEY>`) so placeholder badges never falsely trigger Zero-Leak Verification failures or remediation loops!
- **Strict Full Mode (`strict_verify=True` / `--strict-verify`):**
  - Retains full-image re-scan across OCR, rules, neighbors, QR, `ner_backend`, and `face_backend` when explicitly requested.
- **Remediation Guard (`L-PL1`):** If any true residual leak is found, `pipeline.py` runs one expanded-padding remediation pass (`text_padding_px=10`) and re-verifies. If residuals persist, `zero_leak_passed` is `False` and `pii-redact` exits with code `1`.

---

## 10. Why `.env` Dark-Mode Screenshots Previously Hit Misses & 32s Latency

Real-world testing on dark-mode `.env` screenshots uncovered three concrete bottlenecks that our upgrade resolves:

1. **Misses on Custom `.env` Keys (`GITHUB_CLIENT_SECRET=...`, `DB_PASSWORD=...`):**
   - Previously, `_GLUED_SECRET_RE` in `label_neighbor.py` normalized the key name and looked for an exact match in `_SINGLE_LABEL_MAP` (which only had `password`, `secret`, `apikey`, `token`, etc. — not `githubclientsecret` or `dbpassword`).
   - Meanwhile, `_is_generic_high_entropy_secret()` in `patterns.py` required `len >= 20` and rejected tokens containing `/`, so shorter or slash-containing tokens were skipped.
2. **Whole-Word Masking Destroyed Key Context:**
   - When `KEY=VALUE` was OCR'd as a single `WordBox`, masking `word.box` covered both `KEY=` and `VALUE`, hiding the variable name from downstream AI assistants.
3. **~32 Second Latency on Dark-Mode Screenshots:**
   - Look at `docs/artifacts/showcase_audit.json`: on a `880x520` image, initial OCR took `4,906.79 ms` and `verification` took `4,615.02 ms` (total `11,411.48 ms`).
   - On larger dark-mode `.env` screenshots (upscaled up to `2800px`), `prep.py` flagged `is_dark_mode = True` (`median_luma < 90`), causing `RapidOCRBackend` to run **two full-image OCR passes** (`ocr_rgb` + `dark_variant_rgb`). Then `LayoutLMv3` ran on the dense text chunks. Then `verify_zero_leak()` called `load_and_prepare(sanitized_rgb)` — which was **still dark mode**, triggering **two MORE full-image RapidOCR passes** plus **another full-image `LayoutLMv3` pass** (and if a single character edge leaked, another full re-scan!). Running 4–6 full-image OCR passes + 2–3 Transformer passes on CPU drove latency to **~32 seconds**.

### How Our Fixes Resolved Both Issues
1. **`.env` Value Slicing (`env-slicer`, commit `318ef0e`):** `slice_word_geometry()` + `_classify_key()` + `_URL_CREDS_RE` + relaxed `=`-assigned entropy (`>= 12` chars) catch `GITHUB_CLIENT_SECRET=...`, `DB_PASSWORD=...`, `STRIPE_API_KEY=...`, and `redis://user:pass@host` while keeping variable names unmasked.
2. **Cropped Fast Verification & Placeholder Badges (`masking-perf`, commit `b853bf9`):** `verify_cropped_regions()` runs single-pass grayscale OCR only on merged padded crops (`crop_padding_px=40`, `merge_gap_px=48`) instead of dual-pass full-image dark OCR + full-image `LayoutLMv3`. Verified on a `1000x620` dark-mode `.env` benchmark test (`test_pipeline_e2e.py`): verification time dropped from `2,555.1 ms` to **`925.2 ms`**, bringing total `FAST` pipeline latency to **`4,377.6 ms` (< 5 s)** while `PLACEHOLDER` badges preserve key/category readability.

---

## 11. CLI, Python API, Streamlit UI & Benchmark Suite

### CLI (`pii-redact`)
```bash
uv run pii-redact input.png --out output_redacted.png --audit audit.json --mode auto --ocr rapidocr --style placeholder
```
- `--style` / `-s`: `placeholder` (default deep-slate `<TAG>` badge) or `black` (solid `(0,0,0)` box).
- `--strict-verify`: Run full-image re-scan instead of fast cropped verification.
- Refuses to overwrite the input image in place unless `--in-place` is explicitly passed (`L-PL4`).
- Exit codes: `0` (success + zero-leak passed), `1` (zero-leak verification failed), `2` (invalid input / missing `--mode full` bundle / overwrite guard).

### Python API (`pii_redactor.pipeline`)
```python
from pii_redactor import redact_image

result = redact_image(
    "screenshot.png",
    out_path="safe.png",
    audit_path="audit.json",
    mode="auto",
    style="placeholder",
    strict_verify=False,
)
print(result.audit.zero_leak_passed, result.audit.counts)
```

### Streamlit Showcase UI (`src/pii_redactor/ui_app.py`)
```bash
uv run streamlit run src/pii_redactor/ui_app.py
```
- **Tab 1 — Live Privacy Filter:** Supports deterministic synthetic demo presets (`load_demo_presets()`) or in-memory image uploads (`decode_image_bytes`), sidebar controls for **Replacement Style** (`REDACTION_STYLE_OPTIONS`: Placeholder Badge vs Solid Black), **Zero-Leak Verification** (`VERIFY_MODE_OPTIONS`: Fast Cropped vs Strict Full), **Government ID Proof presets** notice (`GOV_ID_PRESET_NOTICE`), color-coded detector overlay (`render_detection_overlay`), per-stage latency chart, secret-free `RedactionAuditLog` viewer, and PNG/JSON downloads.
- **Tab 2 — Training & Benchmark Proof:** Loads `docs/artifacts/metrics.json`, `training_curves.png`, `before_after_f1.png`, and `docs/artifacts/benchmark_results.json`.

### Disjoint Benchmark (`src/pii_redactor/benchmark.py`)
```bash
uv run python -m pii_redactor.benchmark --count 8 --mode both --out-json docs/artifacts/benchmark_results.json
```
- Uses `_boxes_match()` (`IoU >= 0.35`, or coverage overlap $\ge 0.70$ with $\text{pred\_area} \le 4 \cdot \text{gt\_area}$) to score word-level vs phrase-level boxes fairly (`L-BM2`).
- Computes `_polygon_redaction_fraction()` verifying $\ge 85\%$ of ground-truth pixels are wiped (`L-BM3`) to report honest `pixel_redaction_rate` and `true_pixel_leak_rate`.

---

## 12. Known Limitations & Future Roadmap

1. **Small/Blurry Text Under 8px:** Extreme downscaled thumbnails can fall below OCR legibility even after `2x` bicubic upscaling.
2. **English-Focused NER/OCR:** `RapidOCR` default models and `LayoutLMv3-base` / `en_core_web_sm` are optimized for Latin/English scripts and Indian IDs (`Aadhaar`, `PAN`).
3. **Long Sequences (>510 tokens):** `LayoutLMv3Detector` processes sequential `510`-token windows; entities spanning a chunk boundary are protected by word-level backoff, though cross-chunk global context is bounded per window.
4. **Planned `T-013` Local Sidecar:** Optional local `FastAPI` + `uvicorn` HTTP sidecar for browser agents (listed in `ai/ROADMAP.md` & `ai/DEPENDENCIES.md` awaiting approval).
