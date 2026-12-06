# HANDOVER — on-device-pii-redactor

> **What this is:** Living context so a brand-new chat session can continue seamlessly. Overwrite it at the end of every session — it is a *current state*, not a history.
> **Start of session:** the AI reads this first. **End of session:** the AI rewrites it.

**Last updated:** 2026-12-06 by Gemini 4 Hydrogen

## Current goal
Build the 4-layer local visual PII & credential redaction pipeline incrementally from `ai/ROADMAP.md`.

## Where we are
- Done:
  - `T-001`: Locked project specification, offline/zero-secret-log constraints, architecture, Mermaid data flow, and decisions (`D-001`–`D-005`).
  - `T-002`: Pinned Python `3.12` via `uv`, approved core packages in `ai/DEPENDENCIES.md`, initialized `pyproject.toml`, `src/pii_redactor/`, `tests/test_smoke.py`, synced `.venv`, and verified `ruff`, `mypy`, `pytest`, and core library imports.
- In progress: None.
- Blocked: None.

## Next step (exactly one)
T-003 Core data models & image preprocessor (`ai/ROADMAP.md`).

## Files touched last session
- `AGENTS.md`, `README.md`, `.gitignore`, `.python-version`, `pyproject.toml`, `uv.lock`, `src/pii_redactor/__init__.py`, `tests/test_smoke.py`, `ai/*`

## Gotchas / things to remember
- System Python is `3.14.10`, so always run commands through `uv run ...` (which uses `.python-version` = `3.12` / `cpython-3.12.13`).
- `mediapipe==1.3.0` is installed; check its exact face detection API (`mp.tasks.vision.FaceDetector` vs `solutions`) when implementing `T-008`.
- `spacy==3.8.18` and `presidio-analyzer==2.2.362` are installed; for `T-007` we'll need the `en_core_web_sm` model downloaded locally once for offline NER.

## Open questions for me
- None blocking `T-003`; ready to start implementing `models.py` and `prep.py` when you say go.
