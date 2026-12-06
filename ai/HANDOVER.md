# HANDOVER — on-device-pii-redactor

> **What this is:** Living context so a brand-new chat session can continue seamlessly. Overwrite it at the end of every session — it is a *current state*, not a history.
> **Start of session:** the AI reads this first. **End of session:** the AI rewrites it.

**Last updated:** 2026-12-06 by Gemini 4 Hydrogen

## Current goal
Build the Path 3 (`LayoutLMv3` INT8 ONNX + deterministic core + BlazeFace/QR) local privacy redactor task-by-task using the Pair Programming & Loophole Gate.

## Where we are
- Done:
  - `T-001`–`T-006`: Core pipeline layers `prep.py`, `ocr/` (with rotated polygon + virtual deskewing), `detectors/checksums.py`, `detectors/patterns.py`, and `detectors/label_neighbor.py`.
  - `T-007a`: Built `training/generate_layout_corpus.py` (disjoint Indian/dark-mode/skewed UI corpus), `training/hf_dataset_adapter.py` (`ai4privacy/pii-masking-300k` span renderer + `WebPII`/visual HF mapper), `training/colab_finetune_layoutlmv3.py` (Colab GPU fine-tuning + Before/After `seqeval` F1 + ONNX opset 17 export + INT8 quantization + parity check + `pii_ner_onnx.zip`), `training/README.md`, and `tests/test_training_corpus.py` (`33/33` tests passing).
- In progress: None.
- Blocked: None.

## Next step (exactly one)
T-007b Local multimodal `LayoutLMv3` ONNX & Presidio baseline detector (`ai/ROADMAP.md`) — **remember Rule 0: present feature brief + loopholes to the user BEFORE writing code** (and confirm approving `tokenizers` + `onnxruntime` in `ai/DEPENDENCIES.md`).

## Files touched last session
- `training/__init__.py`, `training/generate_layout_corpus.py`, `training/hf_dataset_adapter.py`, `training/colab_finetune_layoutlmv3.py`, `training/README.md`
- `pyproject.toml`, `tests/test_training_corpus.py`
- `ai/ROADMAP.md`, `ai/HANDOVER.md`, `ai/MODELS.md`, `ai/DIFFS.md`, `ai/ROLLBACK.md`

## Gotchas / things to remember
- Use `uv run --offline ...` (or `--no-sync`) in sandboxed runs after editing `pyproject.toml` so `uv` does not attempt PyPI DNS lookups.
- The Colab script (`training/colab_finetune_layoutlmv3.py`) is ready to run on Colab GPU anytime to produce `models/pii_ner_onnx/`; `T-007b` can be tested locally with a synthetic tiny ONNX fixture while waiting for or plugging in the Colab-trained bundle.

## Open questions for me
- Ready to begin the **pair programming loophole hunt for `T-007b`** (`detectors/multimodal.py` & `detectors/ner.py`, plus approving `tokenizers` & `onnxruntime` in `DEPENDENCIES.md`) when you are.
