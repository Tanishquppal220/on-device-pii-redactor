# HANDOVER — on-device-pii-redactor

> **What this is:** Living context so a brand-new chat session can continue seamlessly. Overwrite it at the end of every session — it is a *current state*, not a history.
> **Start of session:** the AI reads this first. **End of session:** the AI rewrites it.

**Last updated:** 2026-12-06 by Gemini 4 Hydrogen

## Current goal
Build the Path 3 (`LayoutLMv3` INT8 ONNX + deterministic core + BlazeFace/QR) local privacy redactor task-by-task using the Pair Programming & Loophole Gate.

## Where we are
- Done:
  - `T-001`–`T-007b`: Spec, Python `3.12` env, `models.py`, `prep.py`, pluggable `OCRBackend` + rotated deskewing, deterministic rules/checksums, spatial Label-Neighbor, Colab `LayoutLMv3` script + hybrid corpus, offline `LayoutLMv3Detector` + `PresidioBaselineDetector`.
  - `T-008`: Implemented `BlazeFaceDetector` (MediaPipe Tasks API `mp.tasks.vision.FaceDetector` with inverse-affine rotation mapping for tilted photos `L-FQ2`), `HaarCascadeFaceDetector` zero-download fallback (`L-FQ1`), `AdaptiveFaceDetector`, `detect_qr_codes` (`cv2.QRCodeDetector.detectMulti` + dark-mode inverted pass `L-FQ3`), and `tests/test_faces_qr.py` (`41/41` tests passing).
- In progress: None.
- Blocked: None.

## Next step (exactly one)
T-009 Pixel masking & Zero-Leak Verification pass (`ai/ROADMAP.md`) — **remember Rule 0: present feature brief + loopholes to the user BEFORE writing code.**

## Files touched last session
- `src/pii_redactor/detectors/__init__.py`, `src/pii_redactor/detectors/faces.py`, `src/pii_redactor/detectors/qr.py`, `tests/test_faces_qr.py`
- `ai/ROADMAP.md`, `ai/HANDOVER.md`, `ai/MODELS.md`, `ai/DIFFS.md`, `ai/ROLLBACK.md`

## Gotchas / things to remember
- `mediapipe==1.3.0` removed `mp.solutions` and does not bundle `.tflite` files; `AdaptiveFaceDetector` uses `models/blaze_face_short_range.tflite` when present locally and falls back cleanly to OpenCV's bundled Haar cascade (`haarcascade_frontalface_default.xml`) without network calls.
- Next is `T-009` (`masking.py` + `verifier.py`): use `cv2.fillPoly` when `detection.polygon` is present (so tilted 45°/60° text and QRs mask tightly!), pixelation + Gaussian blur for `FACE`, and fail loudly on any residual readable leak!

## Open questions for me
- Ready to begin the **pair programming loophole hunt for `T-009`** (`masking.py` & `verifier.py`) when you are.
