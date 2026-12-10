# HANDOVER — on-device-pii-redactor

> **What this is:** Living context so a brand-new chat session can continue seamlessly. Overwrite it at the end of every session — it is a *current state*, not a history.
> **Start of session:** the AI reads this first. **End of session:** the AI rewrites it.

**Last updated:** 2026-12-10 by Gemini 4 Hydrogen

## Current goal
Viva-ready repository with curated Top-6 validation images in `training/yolo/images/` and visual interactive presentation + study guide suite in `docs/`.

## Where we are
- Done:
  - `T-001`–`T-012` + Swarm Upgrade (`YOLO26n` ID ONNX `9.45 MB`, `LayoutLMv3` INT8 ONNX `235.68 MB`, `.env` sub-word slicing, cropped zero-leak verification, Streamlit showcase UI).
  - **Viva Validation Curation (`scripts/select_viva_images.py`, `tests/test_viva_selector.py`):**
    - Evaluated all `1,119` images (`1,089` `.jpg` + `30` `.tif`) in `training/yolo/images/` using `RedactionPipeline(mode="auto", style="placeholder")` (`876` eligible, `0` errors).
    - Visually verified and kept only the Top 6 diverse validation images in `training/yolo/images/` (`pii_detection_5q42u_jbbmc_001630.jpg`, `pan_1.8k_jyaxt_000341.jpg`, `adhaar_pan_8i10k_000293.jpg`, `pii_detection_5q42u_jbbmc_001973.jpg`, `pii_detection_5q42u_jbbmc_001770.jpg`, `midv500_000007.tif`), archiving the remaining `1,113` safely in `training/yolo/images_archive/`.
    - Saved secret-free selection report (`training/yolo/viva_selection_report.json`) and 3-panel previews (`training/yolo/viva_preview/`), and added `.tif`/`.tiff` support to `src/pii_redactor/ui_app.py`.
  - **Visual Viva Presentation & Study Guide Suite:**
    - Redesigned `docs/viva_presentation.html` in the clean Notion-editorial light theme (`StudentRank_Presentation.html` style) with 16 slides, custom inline SVG diagrams, interactive rule/mode/Top-6 widgets, Grid Overview (`G`), Viva Notes Drawer (`N`), PDF export, and Fullscreen (`F`) + floating fullscreen controls.
    - Created `docs/viva_guide.html` (interactive 5-layer visual explorer, CV/math visual cheat-sheet, filterable examiner Q&A flashcards, Top-6 live demo cards), `docs/VIVA_QUESTIONS_AND_ANSWERS.md`, and `docs/PRESENTATION_SCRIPT.md`, cross-linked from `README.md` and `docs/PROJECT_COMPLETE_GUIDE.md`.
    - Added `docs/COMPUTER_VISION_VIVA_STUDY_GUIDE.md`, grounded in the architecture, model reports, training notebooks, and runtime code; it records the unresolved YOLO output-shape mismatch (`[1, 300, 6]` notebook assertion vs. `[1, 1000, 6]` bundle metadata).
- In progress: None.
- Blocked: None.

## Next step (exactly one)
Run `uv run streamlit run src/pii_redactor/ui_app.py` (or open `docs/viva_presentation.html` in a browser) for the live viva demonstration using the 6 curated images in `training/yolo/images/`.

## Files touched last session
- `scripts/select_viva_images.py`, `tests/test_viva_selector.py`, `src/pii_redactor/ui_app.py`
- `docs/viva_presentation.html`, `docs/viva_guide.html`, `docs/VIVA_QUESTIONS_AND_ANSWERS.md`, `docs/PRESENTATION_SCRIPT.md`, `docs/COMPUTER_VISION_VIVA_STUDY_GUIDE.md`, `docs/PROJECT_COMPLETE_GUIDE.md`, `README.md`
- `ai/HANDOVER.md`, `ai/DIFFS.md`, `ai/DECISIONS.md`
- Gitignored runtime outputs: `training/yolo/images/` (6 kept), `training/yolo/images_archive/` (1,113 moved), `training/yolo/viva_preview/`, `training/yolo/viva_selection_report.json`

## Gotchas / things to remember
- `training/yolo/` is gitignored; `docs/viva_presentation.html` (Slide 14) and `docs/viva_guide.html` (`#demo`) reference the local Top-6 previews in `../training/yolo/viva_preview/` so dataset photos never enter git history.
- If you ever need the full 1,119-image validation set restored, move files back from `training/yolo/images_archive/` to `training/yolo/images/`.

## Open questions for me
- None — ready for viva presentation & live validation demo.
