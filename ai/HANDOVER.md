# HANDOVER — on-device-pii-redactor

> **What this is:** Living context so a brand-new chat session can continue seamlessly. Overwrite it at the end of every session — it is a *current state*, not a history.
> **Start of session:** the AI reads this first. **End of session:** the AI rewrites it.

**Last updated:** 2026-12-07 by Gemini 4 Hydrogen

## Current goal
Build the Path 3 (`LayoutLMv3` INT8 ONNX + deterministic core + BlazeFace/QR) local privacy redactor task-by-task using the Pair Programming & Loophole Gate.

## Where we are
- Done:
  - `T-001`–`T-009`: Spec, Python `3.12` env, `models.py`, `prep.py`, pluggable `OCRBackend` + rotated deskewing, deterministic rules/checksums, spatial Label-Neighbor, Colab `LayoutLMv3` script + hybrid corpus, offline `LayoutLMv3Detector` + `PresidioBaselineDetector`, BlazeFace/Haar & Multi-QR, pixel masking & Zero-Leak Verification.
  - `T-010`: Implemented `RedactionPipeline` + `redact_image` (`pipeline.py` with `auto`/`fast`/`full` modes, cross-layer deduplication preserving visual detections `L-PL2`, 2-pass remediation `L-PL1`, eager `--mode full` bundle check), `pii-redact` Typer CLI (`cli.py` + `pyproject.toml` `[project.scripts]` with `--in-place` overwrite guard `L-PL4`), hardened `label_neighbor.py` against `Key: Value` row leakage below redacted inline labels, and `tests/test_pipeline_e2e.py` (`48/48` tests passing).
- In progress: Colab `LayoutLMv3` training (user running externally while we build).
- Blocked: None.

## Next step (exactly one)
T-011 Synthetic benchmark generator & evaluator (`ai/ROADMAP.md`) — **remember Rule 0: present feature brief + loopholes to the user BEFORE writing code.**

## Files touched last session
- `src/pii_redactor/__init__.py`, `src/pii_redactor/pipeline.py`, `src/pii_redactor/cli.py`, `src/pii_redactor/detectors/label_neighbor.py`, `pyproject.toml`, `tests/test_pipeline_e2e.py`
- `ai/ROADMAP.md`, `ai/HANDOVER.md`, `ai/MODELS.md`, `ai/DIFFS.md`, `ai/ROLLBACK.md`

## Gotchas / things to remember
- `pyproject.toml` added `[project.scripts] pii-redact = "pii_redactor.cli:main"`; run `uv sync --offline` (or `uv run --offline pii-redact ...`) when testing the console script binary directly.
- Next is `T-011` (`benchmark.py`): measure Precision, Recall, F1 (IoU-matched), Zero-Leak Pass Rate, and p50/p95 ms/image across `fast` vs `full` (`LayoutLMv3`) modes on disjoint holdout screenshots!

## Open questions for me
- Ready to begin the **pair programming loophole hunt for `T-011`** (`benchmark.py`) when you are (or plug in `models/pii_ner_onnx/` if Colab finished!).
