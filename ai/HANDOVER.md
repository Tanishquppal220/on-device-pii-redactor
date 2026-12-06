# HANDOVER — on-device-pii-redactor

> **What this is:** Living context so a brand-new chat session can continue seamlessly. Overwrite it at the end of every session — it is a *current state*, not a history.
> **Start of session:** the AI reads this first. **End of session:** the AI rewrites it.

**Last updated:** 2026-12-07 by Gemini 4 Hydrogen

## Current goal
Build the Path 3 (`LayoutLMv3` INT8 ONNX + deterministic core + BlazeFace/QR) local privacy redactor task-by-task using the Pair Programming & Loophole Gate.

## Where we are
- Done:
  - `T-001`–`T-008`: Spec, Python `3.12` env, `models.py`, `prep.py`, pluggable `OCRBackend` + rotated deskewing, deterministic rules/checksums, spatial Label-Neighbor, Colab `LayoutLMv3` script + hybrid corpus, offline `LayoutLMv3Detector` + `PresidioBaselineDetector`, BlazeFace/Haar & Multi-QR.
  - `T-009`: Implemented `apply_redactions` (`masking.py`: basis-aligned padded black polygons/boxes + irreversible pixelate+Gaussian face blur + immutable buffer `L-MV1`–`L-MV4`), `verify_zero_leak` (`verifier.py`), and `tests/test_masking_verifier.py` (`44/44` tests passing).
- In progress: Colab `LayoutLMv3` training (user running externally while we build).
- Blocked: None.

## Next step (exactly one)
T-010 End-to-end pipeline & `pii-redact` CLI (`ai/ROADMAP.md`) — **remember Rule 0: present feature brief + loopholes to the user BEFORE writing code.**

## Files touched last session
- `src/pii_redactor/masking.py`, `src/pii_redactor/verifier.py`, `tests/test_masking_verifier.py`
- `ai/ROADMAP.md`, `ai/HANDOVER.md`, `ai/MODELS.md`, `ai/DIFFS.md`, `ai/ROLLBACK.md`

## Gotchas / things to remember
- `apply_redactions` uses `_pad_polygon` along the polygon's local `(u, v)` basis so long, thin 45°/60° tilted strips expand evenly along both length and thickness without turning into giant squares.
- Next is `T-010` (`pipeline.py` + `cli.py` + `[project.scripts]` `pii-redact` entrypoint in `pyproject.toml`).

## Open questions for me
- Ready to begin the **pair programming loophole hunt for `T-010`** (`pipeline.py` & `cli.py`) when you are.
