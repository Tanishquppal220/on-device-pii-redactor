# HANDOVER — on-device-pii-redactor

> **What this is:** Living context so a brand-new chat session can continue seamlessly. Overwrite it at the end of every session — it is a *current state*, not a history.
> **Start of session:** the AI reads this first. **End of session:** the AI rewrites it.

**Last updated:** 2026-12-06 by Gemini 4 Hydrogen

## Current goal
Build the Path 3 (`LayoutLMv3` INT8 ONNX + deterministic core + BlazeFace/QR) local privacy redactor task-by-task using the Pair Programming & Loophole Gate.

## Where we are
- Done:
  - Applied `D-006` (Pair Programming & Loophole Gate in `AGENTS.md` and `ai/CHECKLIST.md`) and `D-007` (Path 3 Multimodal `LayoutLMv3` Colab GPU -> INT8 ONNX + `cv2.QRCodeDetector` in `ai/` docs and `.gitignore`).
  - `T-003`: Implemented `src/pii_redactor/models.py`, `src/pii_redactor/prep.py`, and `tests/test_prep.py` covering all 6 agreed loopholes (`L1`–`L6`), verified with `ruff`, `mypy --strict`, and `pytest` (`8 passed`).
- In progress: None.
- Blocked: None.

## Next step (exactly one)
T-004 Pluggable `OCRBackend` & line reconstruction (`ai/ROADMAP.md`) — **remember Rule 0: present feature brief + loopholes to the user BEFORE writing code.**

## Files touched last session
- `AGENTS.md`, `.gitignore`, `ai/CHECKLIST.md`, `ai/DECISIONS.md`, `ai/ARCHITECTURE.md`, `ai/FLOW.md`, `ai/DEPENDENCIES.md`, `ai/ROADMAP.md`, `ai/HANDOVER.md`, `ai/MODELS.md`, `ai/DIFFS.md`, `ai/ROLLBACK.md`
- `src/pii_redactor/models.py`, `src/pii_redactor/prep.py`, `tests/test_prep.py`

## Gotchas / things to remember
- Always run commands via `uv run ...` (`.python-version` = `3.12` / `cpython-3.12.13`; system Python is `3.14.10`).
- `NumPy` array inputs to `load_and_prepare` are expected in **RGB** (or grayscale / RGBA) order — remember `cv2.imread` reads BGR, so load via `load_and_prepare(path)` rather than raw `cv2.imread`!
- Before implementing `T-007b`, ask user approval in `ai/DEPENDENCIES.md` to declare `tokenizers` and `onnxruntime` directly in `pyproject.toml`.

## Open questions for me
- Ready to begin the **pair programming loophole hunt for `T-004`** (`OCRBackend` + `line_builder.py`) when you are.
