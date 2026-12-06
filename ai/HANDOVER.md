# HANDOVER — on-device-pii-redactor

> **What this is:** Living context so a brand-new chat session can continue seamlessly. Overwrite it at the end of every session — it is a *current state*, not a history.
> **Start of session:** the AI reads this first. **End of session:** the AI rewrites it.

**Last updated:** 2026-12-06 by Gemini 4 Hydrogen

## Current goal
Build the Path 3 (`LayoutLMv3` INT8 ONNX + deterministic core + BlazeFace/QR) local privacy redactor task-by-task using the Pair Programming & Loophole Gate.

## Where we are
- Done:
  - `T-001`–`T-004`: Spec, Python `3.12` env, `models.py`, `prep.py`, pluggable `OCRBackend` (`RapidOCRBackend`, `TesseractBackend`), `line_builder.py`.
  - `T-004b`: Preserved oriented 4-point `polygon` on `WordBox`/`Detection`, added `PreparedImage.map_polygon_to_original`, added `RapidOCR` `text_cls` batch orientation check (fixing reversed `char_polygons` on 90°/135°/180° upside-down crops), and added virtual-upright coordinate deskewing in `line_builder.py` (`19/19` tests passing across 45°, 60°, 180°, and mixed-angle layouts).
- In progress: None.
- Blocked: None.

## Next step (exactly one)
T-005 Deterministic rules, checksums & OCR typo tolerance (`ai/ROADMAP.md`) — **remember Rule 0: present feature brief + loopholes to the user BEFORE writing code.**

## Files touched last session
- `src/pii_redactor/models.py`, `src/pii_redactor/prep.py`, `src/pii_redactor/ocr/__init__.py`, `src/pii_redactor/ocr/base.py`, `src/pii_redactor/ocr/rapidocr_backend.py`, `src/pii_redactor/ocr/line_builder.py`
- `tests/test_prep.py`, `tests/test_line_builder.py`
- `ai/DECISIONS.md`, `ai/ROADMAP.md`, `ai/HANDOVER.md`, `ai/MODELS.md`, `ai/DIFFS.md`, `ai/ROLLBACK.md`

## Gotchas / things to remember
- `RapidOCR` returns `char_polygons` in reversed order when `text_cls` flags a crop as `"180"` (e.g., at 90°, 135°, 180° rotations); `RapidOCRBackend` already detects this via batch `text_cls` and un-reverses `char_polygons` before slicing words.
- `TesseractBackend` (`--psm 6`) is suitable for roughly upright screenshots (`<= ~10°` skew); use `RapidOCRBackend` for arbitrary phone-photo angles (`45°`, `60°`, `90°`, `180°`, `270°`).
- For `T-006` (`Label-Neighbor`), `T-007b` (`LayoutLMv3`), and `T-008` (`BlazeFace`), remember to support rotated geometry / `estimate_dominant_angle`!

## Open questions for me
- Ready to begin the **pair programming loophole hunt for `T-005`** (`checksums.py` & `patterns.py`) when you are.
