# MENTAL-MODEL — on-device-pii-redactor

> **What this is:** The system explained in plain English, written for ME. If I can't explain my app without the AI, I've lost control of it. Keep it short and jargon-light.
> **Update when:** the way the system works changes, not for every code edit.

## What the app does (2 sentences)
It is a 100% offline privacy gate that inspects any screenshot or document image on your device before it can be sent to a cloud AI model. It detects sensitive text (IDs, cards, passwords, keys, names, addresses) and human faces, blacks out text and blurs faces irreversibly, verifies no secrets remain readable, and outputs a sanitized image plus a secret-free audit log.

## How it works, as a story
1. A screenshot (PNG/JPG) enters the local pipeline, gets lightly upscaled/cleaned for sharp UI and dark-mode reading, and a pluggable local OCR engine reads every word and its exact pixel box.
2. Nearby words are stitched into horizontal lines (keeping a map back to each word's pixel box), then checked by strict math/regex rules (Aadhaar Verhoeff, card Luhn, PAN, API keys), spatial Label-Neighbor rules (values right/below `Password:`/`CVV:`), local NER (names/addresses), and local BlazeFace (faces).
3. All flagged text boxes are padded and covered with solid black rectangles via OpenCV, faces are pixelated + Gaussian-blurred, and a second verification pass confirms no sensitive values remain readable.

## The 5 things that must never break
1. Zero outbound network calls at runtime — everything runs locally on-device.
2. Never log, print, or save raw PII/secrets in audit logs, errors, or tests.
3. Text masking must be irreversible (solid black boxes, never weak blur).
4. Word-box coordinates must map accurately back to the original image even after upscaling and line stitching.
5. Zero-Leak Verification must never silently pass when a detected secret is still readable in the output.

## If X breaks, look at Y
| Symptom | First place to look |
|---|---|
| Spaced Aadhaar/card not caught | `ocr/line_builder.py` (gap thresholds) or `detectors/checksums.py` (typo normalizer) |
| Black box misaligned / clips characters | `prep.py` (scale factor) or `masking.py` (box padding) |
| Passwords/CVVs missed next to labels | `detectors/label_neighbor.py` (right/below distance thresholds) |
| False positives on order IDs | `detectors/checksums.py` (Verhoeff / Luhn validation) |
| Face not blurred or partial crop | `detectors/faces.py` (BlazeFace confidence / padding) |

## Words I should know
| Term | Plain meaning |
|---|---|
| Verhoeff checksum | Math check built into every real 12-digit Aadhaar number to avoid false alarms on random numbers |
| Luhn checksum | Math check built into real credit/debit card numbers |
| Label-Neighbor rule | Finding an unlabeled secret (like a password) by looking to the right of or below labels like `Password:` or `CVV` |
| NER (Presidio + spaCy) | Local NLP model that recognizes unstructured names, addresses, and organizations |
| BlazeFace (MediaPipe) | Lightweight local face detector for avatars, ID photos, and thumbnails |
| Zero-Leak Verification | Re-scanning the redacted image to prove detected secrets cannot be read back |
