# HANDOVER — on-device-pii-redactor

> **What this is:** Living context so a brand-new chat session can continue seamlessly. Overwrite it at the end of every session — it is a *current state*, not a history.
> **Start of session:** the AI reads this first. **End of session:** the AI rewrites it.

**Last updated:** 2026-12-06 by Gemini 4 Hydrogen

## Current goal
Build the Path 3 (`LayoutLMv3` INT8 ONNX + deterministic core + BlazeFace/QR) local privacy redactor task-by-task using the Pair Programming & Loophole Gate.

## Where we are
- Done:
  - `T-001`–`T-004b`: Spec, Python `3.12` env, `models.py`, `prep.py`, pluggable `OCRBackend` (`RapidOCRBackend`, `TesseractBackend`), rotated-polygon preservation & virtual-upright deskewing in `line_builder.py`.
  - `T-005`: Implemented `detectors/checksums.py` (Verhoeff, Luhn, IIN/BIN prefixes, `try_normalize_digits` with `0.80` ratio guard, `shannon_entropy`) and `detectors/patterns.py` (`detect_rule_pii` for API keys/tokens, Aadhaar, payment cards, PAN, emails, phones, and high-entropy secrets, with `R1`–`R7` loopholes verified in `tests/test_detectors_rules.py`; `25/25` tests passing).
- In progress: None.
- Blocked: None.

## Next step (exactly one)
T-006 Spatial Label-Neighbor secret detector (`ai/ROADMAP.md`) — **remember Rule 0: present feature brief + loopholes to the user BEFORE writing code.**

## Files touched last session
- `src/pii_redactor/detectors/__init__.py`, `src/pii_redactor/detectors/checksums.py`, `src/pii_redactor/detectors/patterns.py`, `tests/test_detectors_rules.py`
- `ai/ROADMAP.md`, `ai/HANDOVER.md`, `ai/MODELS.md`, `ai/DIFFS.md`, `ai/ROLLBACK.md`

## Gotchas / things to remember
- `try_normalize_digits` uses `min_digit_ratio=0.80` for 12–19 digit IDs (so 3 typos in 12 chars like `"BOI123456789"` are rejected) and `0.75` for the 4-digit PAN block (max 1 typo).
- Remember for `T-006` (`Label-Neighbor`): support **rotated/angled layouts** (`polygon` / virtual-upright orientation) so `"Password: Secret"` at `45°`/`60°`/`180°` still finds right/below neighbors accurately!

## Open questions for me
- Ready to begin the **pair programming loophole hunt for `T-006`** (`detectors/label_neighbor.py`) when you are.
