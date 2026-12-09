# On-Device Visual PII & Credential Redactor — Presentation Spoken Script (Slides 01–16)

Use this slide-by-slide spoken script alongside [`docs/viva_presentation.html`](viva_presentation.html) (~8–10 minutes total).  
**Shortcuts while presenting:** `←`/`→` or `Space` to advance slides, `N` for Viva & Speaker Notes, `G` for Slide Grid Overview, `F` for Fullscreen, or click **Export PDF**.  
For tricky examiner follow-ups, see [`docs/VIVA_QUESTIONS_AND_ANSWERS.md`](VIVA_QUESTIONS_AND_ANSWERS.md).

---

## Slide 01 — Title & Executive Overview (~35s)
> "Good morning/afternoon everyone. Today I am presenting the **On-Device Visual PII & Credential Redactor**, a **100% offline, computer-vision-first privacy gate** that sits between image capture and any upload to cloud AI assistants or external servers.  
> Instead of trusting a cloud API with unredacted screenshots or relying on fragile text-only regex, our pipeline combines **CV preprocessing and geometric line reconstruction**, **deterministic checksums and `.env` sub-word slicing**, a fine-tuned **`LayoutLMv3` INT8 ONNX** multimodal model (`0.9750` holdout F1), and an end-to-end **`YOLO26n` NMS-free ONNX** ID-field detector—finished with irreversible pixel masking and a Zero-Leak Verification pass."

---

## Slide 02 — Why Existing Approaches Leak (~35s)
> "Why do existing approaches fail on real screenshots and ID photos? Four reasons stand out:  
> First, **text-only regex and spaCy NER are blind to pixels**—they cannot see faces, QR codes, signatures, rotated phone photos, or icon-only password fields.  
> Second, **cloud redaction leaks first**: sending an unredacted ID or `.env` file to a cloud API exposes the secret before redaction even begins.  
> Third, **Gaussian blur on UI text is risky** and often guessable from character widths.  
> Fourth, **whole-token blackouts destroy developer context**—masking an entire `GITHUB_CLIENT_SECRET=...` line hides which variable was broken."

---

## Slide 03 — Threat Model & Structural Security Invariants (~35s)
> "We designed the codebase around strict, non-negotiable security invariants in `models.py` and `ai/CONSTRAINTS.md`.  
> Every runtime stage executes **100% offline on CPU** with zero cloud SDKs and zero telemetry.  
> Even inside Python memory, `WordBox` and `TextLine` suppress `text` via `Field(repr=False)`, while `Detection` and `RedactionAuditLog` use Pydantic `extra="forbid"` with **no `text` field at all**—making accidental PII leaks in logs, crash traces, or JSON audit files structurally impossible."

---

## Slide 04 — End-to-End 4-Layer Architecture (~45s)
> "Here is the 4-layer architecture end to end:  
> **Layer 0 (`prep.py`)** normalizes EXIF orientation, composites transparency, conditionally upscales small UI text `2x`, and synthesizes a dark-mode `LAB`-CLAHE variant when `median_luma < 90`.  
> **Layer 1 (`ocr/`)** runs pluggable `RapidOCR` or `Tesseract 5` and reconstructs oriented word polygons into `TextLine` objects using virtual-upright geometry.  
> **Layers 2 and 3** run in parallel: deterministic checksums, entropy, and `.env` label-neighbor slicing alongside multimodal `LayoutLMv3` INT8 ONNX and visual `YOLO26n` + BlazeFace/Haar + Multi-QR detectors.  
> **Layer 4** deduplicates across modalities, masks pixels irreversibly, and runs Zero-Leak Verification before emitting the sanitized image and secret-free audit log."

---

## Slide 05 — Layer 0: CV Preprocessing & Exact Coordinate Mapping (~35s)
> "OCR accuracy collapses on low-DPI terminal fonts, transparent PNGs, and dark-mode terminals.  
> `load_and_prepare()` prevents decompression bombs (`<= 40 MP`), fixes smartphone EXIF rotation, flattens alpha channels onto white, and applies conditional bicubic upscaling when `width < 1400` or `min_dim < 1200`.  
> Crucially, when mapping OCR boxes back to original pixels, `from_unscaled()` uses **conservative outer rounding**—`floor` on top-left and `ceil` on bottom-right—so not even a single pixel of a sensitive digit is clipped outside the mask."

---

## Slide 06 — Layer 1: Oriented Polygons & Virtual-Upright Line Builder (~40s)
> "On tilted smartphone photos, standard `y`-coordinate sorting merges unrelated words and scrambles reading order.  
> Instead of blurring the image with raster rotation, `line_builder.py` groups words by baseline angle $\theta$ into `15°` circular buckets, projects polygon vertices mathematically by $-\theta$ into virtual-upright $(x', y')$ space, clusters rows by vertical overlap $\ge 0.5$, and splits across horizontal gaps exceeding `max(24px, 2 * median_height)`—keeping multi-column tables cleanly separated."

---

## Slide 07 — Layer 2A: Deterministic Math, Checksums & False-Positive Guards (~40s)
> *(Cue: Click the interactive rule presets on the slide)*  
> "Deterministic math gives us sub-millisecond precision with near-zero false positives.  
> Aadhaar numbers are validated with the **Verhoeff** checksum over dihedral group $D_5$, catching 100% of single-digit and adjacent-transposition errors.  
> Payment cards require **Luhn** mod-10 **plus** grouping, IIN/BIN prefix, or card context so random 16-digit timestamps aren't flagged.  
> Our `80%` real-digit ratio guard lets us fix OCR lookalikes like `O/0` and `B/8` safely—words like `'BOSSLESS'` never get turned into fake cards—while Shannon entropy (`>= 3.7` bits/char) catches unknown secret tokens."

---

## Slide 08 — Layer 2B: `.env` Value Slicing & Spatial Label-Neighbor (~35s)
> "For unstructured secrets like passwords, PINs, and `.env` variables, `label_neighbor.py` searches right and below in virtual-upright space while blocking separate `Key: Value` rows directly underneath.  
> When OCR reads `GITHUB_CLIENT_SECRET=ghp_...` as one word, `slice_word_geometry()` slices along the word's $(\hat{u}, \hat{v})$ reading basis so **only the secret value** after `=` is masked into `<API_KEY>`, keeping the key name visible. And `env_url_creds` masks only the password inside `postgres://user:pass@host`."

---

## Slide 09 — Layer 3A: Multimodal `LayoutLMv3` INT8 ONNX (~35s)
> "Text-only NER fails on unlabeled addresses, columnar tables, and icon-only secret fields.  
> Our fine-tuned `LayoutLMv3-base` INT8 ONNX model fuses **BPE text**, **`[0..1000]` 2D bounding boxes**, and **`224x224` visual patches** purely via `onnxruntime` and Rust `tokenizers`—with **zero `torch` or `transformers` dependency at runtime**.  
> Long screenshots are chunked at `510` tokens with word-boundary backoff so multi-word entities are never split mid-word."

---

## Slide 10 — Layer 3B: `YOLO26n` NMS-Free ID Detector, Faces & Multi-QR (~40s)
> "Physical Government ID photos introduce glare, holograms, stamps, and non-text biometrics like **signatures** and **ID portraits**.  
> We fine-tuned Ultralytics `YOLO26n` on merged Roboflow Aadhaar/PAN/DL/Passport datasets plus `midv500` and exported a **`9.45 MB` native NMS-free ONNX** model (`[1, 1000, 6]` output, `~77.15 ms` CPU/image) using `640x640` letterboxing (`(114, 114, 114)` pad).  
> Alongside `YOLO26n`, `AdaptiveFaceDetector` (BlazeFace with safe OpenCV 5 Haar fallback) and dual-pass inverted `QRCodeDetector` catch faces and white-on-dark UPI/Aadhaar QR codes."

---

## Slide 11 — Layer 4: Irreversible Masking & Cropped Zero-Leak Verification (~40s)
> "Cross-layer deduplication ranks methods by priority while keeping **visual and text modalities independent** so a face overlapping an address keeps both masks.  
> Masking overwrites 100% of underlying pixels—either solid black or readable `<TAG>` placeholder badges—and pixelates + blurs faces.  
> Crucially, we solved a `~32s` dark-mode bottleneck by replacing full-image re-scans with **`verify_cropped_regions()`**: single-pass grayscale OCR on padded, merged crops (`2,555 ms → 925 ms`), cutting fast dark-mode runtime under `5s` while keeping `--strict-verify` available."

---

## Slide 12 — Training Proof: `LayoutLMv3` & `YOLO26n` Holdout Results (~40s)
> "Every neural claim is backed by disjoint holdout artifacts in `docs/artifacts/`:  
> `LayoutLMv3` jumped from `0.0151` baseline F1 to **`0.9971`** PyTorch and **`0.9750`** INT8 ONNX (`235.68 MB`, `2.03x` compression, `98.55%` token parity).  
> `YOLO26n` jumped from `0.0099` zero-shot `mAP@50` (Recall `0.075`) to **`0.6428` `mAP@50`** and **`0.7014` Recall**, reaching **`0.8889`** on `PHOTO` and **`0.8070`** on `SIGNATURE`."

---

## Slide 13 — End-to-End `T-011` Benchmark & Interactive Mode Explorer (~35s)
> *(Cue: Click `fast` vs `full` mode buttons and Before/After toggle)*  
> "On our disjoint 8-screenshot benchmark (`T-011`), adding `LayoutLMv3` (`full` vs `fast`) boosts overall F1 from **`0.6866` → `0.8810`** and true pixel redaction from **`54.76%` → `85.71%`**, while keeping Zero-Leak Verification at **`100%` pass**.  
> Here you can also see our KYC card and dark-mode `.env` showcases where `GITHUB_CLIENT_SECRET=` stays legible while the secret value is irreversibly replaced."

---

## Slide 14 — Top-6 Validation Showcase (Selected from 1,119 Images) (~40s)
> *(Cue: Click through `#1` to `#6` tabs on the slide)*  
> "To prove generalization across real ID documents, we ran our batch `RedactionPipeline` across all **1,119 validation images** in `training/yolo/images/` (`876` eligible, `0` errors) and kept only the **Top 6** diverse showcase images: a **Latvian Passport** (`001630`), a **handheld PAN card** (`000341`), a **multilingual Aadhaar back card** (`000293`), a **full e-Aadhaar letter** (`001973`), a **low-light PAN card** (`001770`), and an **Albanian National ID** (`midv500_000007`).  
> All 6 pass Zero-Leak Verification (`residual_leaks_count = 0`) with multiple detector layers firing together, while the remaining `1,113` images are safely archived in `training/yolo/images_archive/`."

---

## Slide 15 — Live Demo Flow & CPU Latency Framing (~30s)
> "In real deployment, the user captures a screenshot, redacts it locally via CLI (`pii-redact`) or Streamlit UI, inspects the preview and secret-free audit log, and uploads **only the sanitized image** to cloud AI.  
> On CPU, ~5–10 seconds in `full` mode is an explicit engineering tradeoff: we trade sub-second speed for multi-model offline accuracy and zero external data exposure."

---

## Slide 16 — Honest Limitations, Future Roadmap & Summary (~30s)
> "To be transparent about scope: extremely tiny `<8px` thumbnails, non-Latin scripts, and severe camera glare remain challenging, and our `LayoutLMv3` context is chunked at `510` tokens—which is why Zero-Leak Verification and human preview remain essential.  
> Next on the roadmap (`T-013`) is an optional local FastAPI sidecar for AI browser agents. Thank you—I am happy to run the live demo on our 6 validation images and take questions."
