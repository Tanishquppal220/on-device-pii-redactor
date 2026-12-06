# HANDOVER — on-device-pii-redactor

> **What this is:** Living context so a brand-new chat session can continue seamlessly. Overwrite it at the end of every session — it is a *current state*, not a history.
> **Start of session:** the AI reads this first. **End of session:** the AI rewrites it.

**Last updated:** 2026-12-06 by Gemini 4 Hydrogen

## Current goal
Build the Path 3 (`LayoutLMv3` INT8 ONNX + deterministic core + BlazeFace/QR) local privacy redactor task-by-task using the Pair Programming & Loophole Gate.

## Where we are
- Done:
  - `T-001`–`T-007a`: Spec, Python `3.12` env, `models.py`, `prep.py`, pluggable `OCRBackend` + rotated deskewing, deterministic rules/checksums, spatial Label-Neighbor, Colab `LayoutLMv3` training & hybrid corpus.
  - `T-007b`: Approved `onnxruntime` & `tokenizers` in `ai/DEPENDENCIES.md` & `pyproject.toml`, implemented `LayoutLMv3Detector` (`detectors/multimodal.py` with `512`-token chunking, subword `word_ids` mapping, rotated-image upright projection, and `ModelNotFoundError`), `NERBackend` + strictly offline `PresidioBaselineDetector` (`detectors/ner.py`), and `tests/test_multimodal.py` (`37/37` tests passing).
- In progress: None.
- Blocked: None.

## Next step (exactly one)
T-008 Local MediaPipe BlazeFace & QR code detector (`ai/ROADMAP.md`) — **remember Rule 0: present feature brief + loopholes to the user BEFORE writing code.**

## Files touched last session
- `ai/DEPENDENCIES.md`, `pyproject.toml`, `uv.lock`
- `src/pii_redactor/detectors/__init__.py`, `src/pii_redactor/detectors/multimodal.py`, `src/pii_redactor/detectors/ner.py`, `tests/test_multimodal.py`
- `ai/ROADMAP.md`, `ai/HANDOVER.md`, `ai/MODELS.md`, `ai/DIFFS.md`, `ai/ROLLBACK.md`

## Gotchas / things to remember
- `en_core_web_sm` is NOT installed locally; `PresidioBaselineDetector.is_available()` checks offline and raises `NERModelUnavailableError` without touching the network.
- `LayoutLMv3Detector` expects `models/pii_ner_onnx/{model.int8.onnx, tokenizer.json, label_map.json}` once you run `training/colab_finetune_layoutlmv3.py` in Colab.
- Next is `T-008`: check exact `mediapipe==1.3.0` FaceDetector API & local `.tflite` model handling before writing code.

## Open questions for me
- Ready to begin the **pair programming loophole hunt for `T-008`** (`detectors/faces.py` & `detectors/qr.py`) when you are.
