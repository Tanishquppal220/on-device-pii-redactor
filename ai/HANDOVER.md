# HANDOVER — on-device-pii-redactor

> **What this is:** Living context so a brand-new chat session can continue seamlessly. Overwrite it at the end of every session — it is a *current state*, not a history.
> **Start of session:** the AI reads this first. **End of session:** the AI rewrites it.

**Last updated:** 2026-12-06 by Gemini 4 Hydrogen

## Current goal
Build the Path 3 (`LayoutLMv3` INT8 ONNX + deterministic core + BlazeFace/QR) local privacy redactor task-by-task using the Pair Programming & Loophole Gate.

## Where we are
- Done:
  - `T-001`–`T-005`: Spec, Python `3.12` env, `models.py`, `prep.py`, pluggable `OCRBackend` + rotated virtual-upright deskewing, deterministic rules/checksums/typo tolerance.
  - `T-006`: Extracted shared `VirtualRect`/`to_virtual_rect`/`group_words_by_orientation` (`ocr/line_builder.py`) and `merge_word_geometry` (`detectors/base.py`), implemented `detect_label_neighbors` (`detectors/label_neighbor.py`) handling inline right, stacked below, glued `Label:Secret`, multi-word labels (`API Key:`), UI prose/action/placeholder exclusions, next-label blocking, and rotated `45°`/`180°` forms (`29/29` tests passing).
- In progress: None.
- Blocked: None.

## Next step (exactly one)
T-007a Colab `LayoutLMv3` fine-tuning & synthetic UI corpus generator (`ai/ROADMAP.md`) — **remember Rule 0: present feature brief + loopholes to the user BEFORE writing code.**

## Files touched last session
- `src/pii_redactor/ocr/line_builder.py`, `src/pii_redactor/detectors/__init__.py`, `src/pii_redactor/detectors/base.py`, `src/pii_redactor/detectors/patterns.py`, `src/pii_redactor/detectors/label_neighbor.py`, `tests/test_label_neighbor.py`
- `ai/ROADMAP.md`, `ai/HANDOVER.md`, `ai/MODELS.md`, `ai/DIFFS.md`, `ai/ROLLBACK.md`

## Gotchas / things to remember
- `detect_label_neighbors` relies on `all_label_uids` boundary checking before accepting a right/below candidate so an empty `Password:` box next to `CVV: 482` stops at `CVV:` instead of stealing `482`.
- Next is `T-007a` (Colab `LayoutLMv3` fine-tuning script + disjoint synthetic corpus generator) — ensure strict train/val vs. `T-011` holdout pool separation!

## Open questions for me
- Ready to begin the **pair programming loophole hunt for `T-007a`** (`training/generate_layout_corpus.py` & `training/colab_finetune_layoutlmv3.py`) when you are.
