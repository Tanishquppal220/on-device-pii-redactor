# HANDOVER — on-device-pii-redactor

> **What this is:** Living context so a brand-new chat session can continue seamlessly. Overwrite it at the end of every session — it is a *current state*, not a history.
> **Start of session:** the AI reads this first. **End of session:** the AI rewrites it.

**Last updated:** 2026-12-06 by Gemini 4 Hydrogen

## Current goal
Build the Path 3 (`LayoutLMv3` INT8 ONNX + deterministic core + BlazeFace/QR) local privacy redactor task-by-task using the Pair Programming & Loophole Gate.

## Where we are
- Done:
  - `T-001` & `T-002`: Spec, constraints, `uv` Python `3.12` env, smoke test.
  - `T-003`: `models.py`, `prep.py`, `test_prep.py` (all 6 loopholes `L1`–`L6`).
  - `T-004`: Implemented `OCRBackend` protocol, `RapidOCRBackend` (`return_word_box=True`, RGB->BGR conversion), `TesseractBackend` (`conf == -1` filtering, confidence normalization), `deduplicate_word_boxes` for dark-mode dual-pass, `build_lines` with multi-column gap splitting, and `boxes_for_char_range` (`tests/test_line_builder.py`, 15/15 tests passing).
- In progress: None.
- Blocked: None.

## Next step (exactly one)
T-005 Deterministic rules, checksums & OCR typo tolerance (`ai/ROADMAP.md`) — **remember Rule 0: present feature brief + loopholes to the user BEFORE writing code.**

## Files touched last session
- `src/pii_redactor/ocr/__init__.py`, `src/pii_redactor/ocr/base.py`, `src/pii_redactor/ocr/rapidocr_backend.py`, `src/pii_redactor/ocr/tesseract_backend.py`, `src/pii_redactor/ocr/line_builder.py`, `tests/test_line_builder.py`
- `ai/ROADMAP.md`, `ai/HANDOVER.md`, `ai/MODELS.md`, `ai/DIFFS.md`, `ai/ROLLBACK.md`

## Gotchas / things to remember
- `RapidOCR` returns phrase polygons + per-character `word_boxes` (with `return_word_box=True`) and expects BGR for `np.ndarray` inputs; `RapidOCRBackend` already converts RGB->BGR and splits phrases into word-level `WordBox`es.
- Always run commands via `uv run ...` (`.python-version` = `3.12`).

## Open questions for me
- Ready to begin the **pair programming loophole hunt for `T-005`** (`checksums.py` & `patterns.py`) when you are.
